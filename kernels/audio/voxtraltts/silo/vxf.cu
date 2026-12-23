// vxf.cu: Voxtral TTS's enrolment kernels (vxf.h) - the codec decoder's forward pass with its activations kept, the
// backward pass to the activations, and the STFT / mel losses with their gradients, float32. Ported from nextsycl's
// vxf.cpp (the same names, arguments and arithmetic): a SYCL work-group is a block here, its group reductions block
// reductions over warps, oneMKL's products cuBLAS's. Written for this fit alone (a clip of up to 15 s: a few hundred
// frames, ~1,500 decoder rows, windows of 2 to 16 keys): plain kernels, a block a row (or a row and head).
#include "ns.h"
#include "ns_internal.hpp"
#include "vxf.h"

#include <cublas_v2.h>
#include <climits>
#include <cmath>
#include <mutex>
#include <string>

namespace {
constexpr int WG = 256;         // a row's block
constexpr int SUM_WG = 512;     // the one block of a sum
constexpr int64_t WMAX = 64;    // the widest window (its scores in registers)
constexpr int64_t SMAX = WMAX + 1;

inline unsigned blocks(int64_t n, int t = 256) { return (unsigned) ((n + t - 1) / t); }

__device__ inline float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ inline float warp_min(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fminf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ inline int warp_imin(int v) {
    for (int o = 16; o > 0; o >>= 1) v = min(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// a block's sum (blockDim.x a multiple of 32, at most 1024); every thread gets it, the same order every run
__device__ float block_sum(float v) {
    __shared__ float part[32];
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) part[wi] = v;
    __syncthreads();
    const float r = warp_sum(lane < nw ? part[lane] : 0.0f);
    __syncthreads();
    return r;
}
__device__ float block_min(float v) {
    __shared__ float part[32];
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_min(v);
    __syncthreads();
    if (lane == 0) part[wi] = v;
    __syncthreads();
    const float r = warp_min(lane < nw ? part[lane] : INFINITY);
    __syncthreads();
    return r;
}
__device__ int block_imin(int v) {
    __shared__ int part[32];
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_imin(v);
    __syncthreads();
    if (lane == 0) part[wi] = v;
    __syncthreads();
    const int r = warp_imin(lane < nw ? part[lane] : INT_MAX);
    __syncthreads();
    return r;
}
__device__ inline float sgn(float x) { return (float) ((x > 0.0f) - (x < 0.0f)); }

cublasHandle_t blas(ns_gpu* g) {
    static std::mutex mu;
    static cublasHandle_t h[64] = {};
    std::lock_guard<std::mutex> lk(mu);
    if (g->dev < 0 || g->dev >= 64) return nullptr;
    if (!h[g->dev] && cublasCreate(&h[g->dev]) != CUBLAS_STATUS_SUCCESS) return nullptr;
    cublasSetStream(h[g->dev], g->q);
    return h[g->dev];
}

__global__ void rms_k(const float* x, int64_t ldx, int64_t n, const float* w, float eps, float* y, int64_t ldy, float* rstd) {
    const int64_t r = blockIdx.x;
    const int t = threadIdx.x;
    const float* xr = x + r * ldx;
    float s = 0.0f;
    for (int64_t k = t; k < n; k += WG) s += xr[k] * xr[k];
    s = block_sum(s);
    const float rs = 1.0f / sqrtf(s / (float) n + eps);
    for (int64_t k = t; k < n; k += WG) y[r * ldy + k] = xr[k] * rs * w[k];
    if (t == 0) rstd[r] = rs;
}

__global__ void rms_bwd_k(const float* dy, int64_t ldy, const float* x, int64_t ldx, int64_t n, const float* w, const float* rstd, float* dx,
                          int64_t ldd, int acc) {
    const int64_t r = blockIdx.x;
    const int t = threadIdx.x;
    const float *xr = x + r * ldx, *dr = dy + r * ldy;
    float s = 0.0f;
    for (int64_t k = t; k < n; k += WG) s += xr[k] * w[k] * dr[k];
    s = block_sum(s);
    const float rs = rstd[r], c = rs * rs * rs * s / (float) n;
    for (int64_t k = t; k < n; k += WG) {
        const float v = rs * w[k] * dr[k] - xr[k] * c;
        if (acc) dx[r * ldd + k] += v;
        else dx[r * ldd + k] = v;
    }
}

// a block a (query, head), D lanes (rounded up to a warp; the lanes past D hold 0 and write nothing)
__global__ void attn_k(const float* q, int64_t qs, const float* k, int64_t ks, const float* v, int64_t vs, int64_t H, int64_t D, int64_t W,
                       float scale, float* p, float* out) {
    const int64_t row = blockIdx.x, i = row / H, h = row % H, d = threadIdx.x;
    const bool on = d < D;
    const int64_t S = W + 1;
    // upstream's get_alibi_slopes for a power of two: r^h, r = 2^(-8 / H)
    const float slope = exp2f(-8.0f * (float) h / (float) H);
    const float qd = on ? q[i * qs + h * D + d] : 0.0f;
    const int64_t j0 = i - W > 0 ? i - W : 0;
    float sc[SMAX];
    float mx = -INFINITY;
    for (int64_t j = j0; j <= i; ++j) {
        const float s = block_sum(on ? qd * k[j * ks + h * D + d] : 0.0f) * scale + slope * (float) (j - i);
        sc[j - j0] = s;
        mx = fmaxf(mx, s);
    }
    float sum = 0.0f;
    for (int64_t j = j0; j <= i; ++j) {
        sc[j - j0] = expf(sc[j - j0] - mx);
        sum += sc[j - j0];
    }
    const float inv = 1.0f / sum;
    if (on) {
        float acc = 0.0f;
        for (int64_t j = j0; j <= i; ++j) acc += sc[j - j0] * inv * v[j * vs + h * D + d];
        out[i * H * D + h * D + d] = acc;
        for (int64_t t = d; t < S; t += D) {
            const int64_t j = i - W + t;
            p[(i * H + h) * S + t] = j >= j0 ? sc[j - j0] * inv : 0.0f;
        }
    }
}

// each query: the softmax's backward (ds) and dq
__global__ void attn_bwd_q_k(const float* dout, const float* k, int64_t ks, const float* v, int64_t vs, const float* p, int64_t H, int64_t D, int64_t W,
                             float scale, float* ds, float* dq, int64_t dqs) {
    const int64_t row = blockIdx.x, i = row / H, h = row % H, d = threadIdx.x;
    const bool on = d < D;
    const int64_t S = W + 1;
    const float od = on ? dout[i * H * D + h * D + d] : 0.0f;
    const int64_t j0 = i - W > 0 ? i - W : 0;
    const float* pr = p + (i * H + h) * S;
    float dp[SMAX];
    float di = 0.0f;
    for (int64_t j = j0; j <= i; ++j) {
        const float x = block_sum(on ? od * v[j * vs + h * D + d] : 0.0f);
        dp[j - j0] = x;
        di += pr[j - i + W] * x;
    }
    float acc = 0.0f;
    for (int64_t j = j0; j <= i; ++j) {
        const float s = pr[j - i + W] * (dp[j - j0] - di);
        dp[j - j0] = s;
        if (on) acc += s * k[j * ks + h * D + d];
    }
    if (on) {
        dq[i * dqs + h * D + d] = acc * scale;
        for (int64_t t = d; t < S; t += D) {
            const int64_t j = i - W + t;
            ds[(i * H + h) * S + t] = j >= j0 ? dp[j - j0] : 0.0f;
        }
    }
}

// each key: the queries that saw it (i in [j, j + W])
__global__ void attn_bwd_kv_k(const float* dout, const float* q, int64_t qs, const float* p, const float* ds, int64_t L, int64_t H, int64_t D, int64_t W,
                              float scale, float* dk, int64_t dks, float* dv, int64_t dvs) {
    const int64_t row = blockIdx.x, j = row / H, h = row % H, d = threadIdx.x;
    if (d >= D) return;
    const int64_t S = W + 1;
    const int64_t i1 = j + W < L - 1 ? j + W : L - 1;
    float ak = 0.0f, av = 0.0f;
    for (int64_t i = j; i <= i1; ++i) {
        const int64_t at = (i * H + h) * S + (j - i + W);
        ak += ds[at] * q[i * qs + h * D + d];
        av += p[at] * dout[i * H * D + h * D + d];
    }
    dk[j * dks + h * D + d] = ak * scale;
    dv[j * dvs + h * D + d] = av;
}

__global__ void swiglu_k(const float* gu, int64_t rows, int64_t n, float* act) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= rows * n) return;
    const int64_t r = id / n, i = id % n;
    const float x = gu[r * 2 * n + i];
    act[id] = x / (1.0f + expf(-x)) * gu[r * 2 * n + n + i];
}

__global__ void swiglu_bwd_k(const float* dact, const float* gu, int64_t rows, int64_t n, float* dgu) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= rows * n) return;
    const int64_t r = id / n, i = id % n;
    const float x = gu[r * 2 * n + i], u = gu[r * 2 * n + n + i], d = dact[id];
    const float s = 1.0f / (1.0f + expf(-x));
    dgu[r * 2 * n + i] = d * u * s * (1.0f + x * (1.0f - s));
    dgu[r * 2 * n + n + i] = d * x * s;
}

__global__ void scale_add_k(const float* x, const float* y, const float* s, int64_t total, int64_t c, float* out) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id < total) out[id] = x[id] + s[id % c] * y[id];
}

__global__ void scale_k(const float* y, const float* s, int64_t total, int64_t c, float* out) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id < total) out[id] = s[id % c] * y[id];
}

__global__ void unfold_k(const float* x, int64_t T, int64_t C, int64_t K, int64_t P, int mode, float* out) {
    const int64_t CK = C * K;
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= T * CK) return;
    const int64_t t = id / CK, r = id % CK, c = r / K, kk = r % K;
    const int64_t u = t + kk;
    const int64_t s = u >= P ? u - P : (mode == 0 ? 0 : P - u);
    out[id] = x[s * C + c];
}

__device__ inline void fold_at(const float* d, int64_t T, int64_t C, int64_t K, int64_t c, int64_t pos, float& acc) {
    for (int64_t kk = 0; kk < K; ++kk) {
        const int64_t t = pos - kk;
        if (t >= 0 && t < T) acc += d[(t * C + c) * K + kk];
    }
}

__global__ void fold_k(const float* d, int64_t L, int64_t C, int64_t K, int64_t P, int mode, int64_t T, float* dx) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= L * C) return;
    const int64_t u = id / C, c = id % C;
    float acc = 0.0f;
    // the padded positions that read row u: its own, and the padding's copies of it
    fold_at(d, T, C, K, c, u + P, acc);
    if (mode == 0 && u == 0)
        for (int64_t pos = 0; pos < P; ++pos) fold_at(d, T, C, K, c, pos, acc);
    if (mode == 1 && u >= 1 && u <= P) fold_at(d, T, C, K, c, P - u, acc);
    dx[id] = acc;
}

__global__ void up_fold_k(const float* y, int64_t l, int64_t C, int64_t K, int64_t s, float* out) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= s * l * C) return;
    const int64_t to = id / C, c = id % C;
    float acc = 0.0f;
    for (int64_t kk = 0; kk < K; ++kk) {
        const int64_t tk = to - kk;
        if (tk >= 0 && tk % s == 0 && tk / s < l) acc += y[(tk / s) * C * K + c * K + kk];
    }
    out[id] = acc;
}

__global__ void up_unfold_k(const float* dout, int64_t l, int64_t C, int64_t K, int64_t s, float* dy) {
    const int64_t CK = C * K;
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= l * CK) return;
    const int64_t t = id / CK, r = id % CK, c = r / K, kk = r % K;
    const int64_t to = t * s + kk;
    dy[id] = to < s * l ? dout[to * C + c] : 0.0f;
}

__global__ void frames_k(const float* x, int64_t n, int64_t N, int64_t hop, const float* win, int64_t nf, float* out) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= nf * N) return;
    const int64_t f = id / N, j = id % N;
    int64_t m = f * hop + j - N / 2;
    m = m < 0 ? -m : (m >= n ? 2 * (n - 1) - m : m);
    out[id] = win[j] * x[m];
}

__device__ inline void frames_at(const float* d, int64_t N, int64_t hop, const float* win, int64_t nf, int64_t m, float& a) {
    const int64_t pp = m + N / 2, lo = pp - N + 1;
    const int64_t f0 = lo <= 0 ? 0 : (lo + hop - 1) / hop, f1 = pp / hop < nf - 1 ? pp / hop : nf - 1;
    for (int64_t f = f0; f <= f1; ++f) {
        const int64_t j = pp - f * hop;
        a += win[j] * d[f * N + j];
    }
}

__global__ void frames_bwd_k(const float* d, int64_t n, int64_t N, int64_t hop, const float* win, int64_t nf, float* dx, int acc) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = 0.0f;
    // the padded positions m that read sample i: its own, and its mirror in either padding
    frames_at(d, N, hop, win, nf, i, a);
    if (i >= 1 && i <= N / 2) frames_at(d, N, hop, win, nf, -i, a);
    if (i <= n - 2 && i >= n - 1 - N / 2) frames_at(d, N, hop, win, nf, 2 * (n - 1) - i, a);
    if (acc) dx[i] += a;
    else dx[i] = a;
}

__global__ void mag_k(const float* re, const float* im, int64_t count, float floor_, float* out) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    const float a = re[id], b = im[id];
    out[id] = fmaxf(sqrtf(a * a + b * b), floor_);
}

__global__ void mag_bwd_k(const float* re, const float* im, const float* dmag, int64_t count, float floor_, float* dre, float* dim) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    const float a = re[id], b = im[id];
    const float m = sqrtf(a * a + b * b);
    const float s = m > floor_ ? dmag[id] / m : 0.0f;
    dre[id] = s * a;
    dim[id] = s * b;
}

__global__ void sum_k(int mode, const float* a, const float* b, int64_t n, float eps, float* out) {
    const int t = threadIdx.x;
    float s = 0.0f;
    for (int64_t i = t; i < n; i += SUM_WG) {
        const float x = mode == 2 ? logf(a[i] + eps) - b[i] : a[i] - b[i];
        s += mode == 1 ? x * x : fabsf(x);
    }
    s = block_sum(s);
    if (t == 0) out[0] = s;
}

__global__ void grad_k(int mode, const float* a, const float* b, int64_t n, float eps, float scale, float* d, int acc) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v;
    if (mode == 0) v = sgn(a[i] - b[i]);
    else if (mode == 1) v = a[i] - b[i];
    else v = sgn(logf(a[i] + eps) - b[i]) / (a[i] + eps);
    v *= scale;
    if (acc) d[i] += v;
    else d[i] = v;
}

__global__ void log_k(const float* a, int64_t n, float eps, float* out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = logf(a[i] + eps);
}

__global__ void argmin_k(const float* d, int64_t ld, int64_t n, const float* cbn, int32_t* idx) {
    const int64_t r = blockIdx.x;
    const int t = threadIdx.x;
    float best = INFINITY;
    int bi = INT_MAX;
    for (int64_t j = t; j < n; j += WG) {
        const float v = cbn[j] - 2.0f * d[r * ld + j];
        if (v < best) {
            best = v;
            bi = (int) j;
        }
    }
    const float m = block_min(best);
    const int w = block_imin(best == m ? bi : INT_MAX);
    if (t == 0) idx[r] = w;
}

}  // namespace

extern "C" {

int ns_audio_vxt_fit_supported(int64_t head, int64_t window) {
    return head > 0 && head % 16 == 0 && head <= 256 && window >= 0 && window <= WMAX ? 1 : 0;
}

int ns_audio_vxt_fit_gemm(ns_gpu* g, int ta, int tb, int64_t M, int64_t N, int64_t K, float alpha, const float* a, int64_t lda, const float* b,
                          int64_t ldb, float beta, float* c, int64_t ldc, int mode) {
    NS_TRY
    if (M <= 0 || N <= 0) return 0;
    if (K <= 0) return ns_fail("ns_audio_vxt_fit_gemm: K must be positive");
    if (mode < 0 || mode > 3) return ns_fail("ns_audio_vxt_fit_gemm: mode 0 to 3");
    NS_CU(cudaSetDevice(g->dev));
    cublasHandle_t h = blas(g);
    if (!h) return ns_fail("ns_audio_vxt_fit_gemm: no cuBLAS handle");
    // row-major C = op(A) op(B) is column-major C^T = op(B)^T op(A)^T: the operands swapped, the flags as given
    const cublasOperation_t oa = ta ? CUBLAS_OP_T : CUBLAS_OP_N, ob = tb ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasComputeType_t ct = mode == 2 ? CUBLAS_COMPUTE_32F_FAST_16BF : mode == 3 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
    const cublasStatus_t st = cublasGemmEx(h, ob, oa, (int) N, (int) M, (int) K, &alpha, b, CUDA_R_32F, (int) ldb, a, CUDA_R_32F, (int) lda, &beta, c,
                                           CUDA_R_32F, (int) ldc, ct, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) return ns_fail("ns_audio_vxt_fit_gemm: cublasGemmEx failed (" + std::to_string((int) st) + ")");
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_rms(ns_gpu* g, const float* x, int64_t ldx, int64_t rows, int64_t n, const float* w, float eps, float* y, int64_t ldy, float* rstd) {
    NS_TRY
    if (rows <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    rms_k<<<(unsigned) rows, WG, 0, g->q>>>(x, ldx, n, w, eps, y, ldy, rstd);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_rms_bwd(ns_gpu* g, const float* dy, int64_t ldy, const float* x, int64_t ldx, int64_t rows, int64_t n, const float* w,
                             const float* rstd, float* dx, int64_t ldd, int acc) {
    NS_TRY
    if (rows <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    rms_bwd_k<<<(unsigned) rows, WG, 0, g->q>>>(dy, ldy, x, ldx, n, w, rstd, dx, ldd, acc);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_attn(ns_gpu* g, const float* q, int64_t qs, const float* k, int64_t ks, const float* v, int64_t vs, int64_t L, int64_t H,
                          int64_t D, int64_t W, float* p, float* out) {
    NS_TRY
    if (!ns_audio_vxt_fit_supported(D, W)) return ns_fail("ns_audio_vxt_fit_attn: heads a multiple of 16 up to 256, a window of 0 to 64");
    if (L <= 0 || H <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    const int threads = (int) ((D + 31) / 32 * 32);
    attn_k<<<(unsigned) (L * H), threads, 0, g->q>>>(q, qs, k, ks, v, vs, H, D, W, 1.0f / sqrtf((float) D), p, out);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_attn_bwd(ns_gpu* g, const float* dout, const float* q, int64_t qs, const float* k, int64_t ks, const float* v, int64_t vs,
                              const float* p, int64_t L, int64_t H, int64_t D, int64_t W, float* ds, float* dq, int64_t dqs, float* dk, int64_t dks,
                              float* dv, int64_t dvs) {
    NS_TRY
    if (!ns_audio_vxt_fit_supported(D, W)) return ns_fail("ns_audio_vxt_fit_attn_bwd: heads a multiple of 16 up to 256, a window of 0 to 64");
    if (L <= 0 || H <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    const float scale = 1.0f / sqrtf((float) D);
    const int threads = (int) ((D + 31) / 32 * 32);
    attn_bwd_q_k<<<(unsigned) (L * H), threads, 0, g->q>>>(dout, k, ks, v, vs, p, H, D, W, scale, ds, dq, dqs);
    NS_LAUNCH_CHECK();
    attn_bwd_kv_k<<<(unsigned) (L * H), threads, 0, g->q>>>(dout, q, qs, p, ds, L, H, D, W, scale, dk, dks, dv, dvs);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_swiglu(ns_gpu* g, const float* gu, int64_t rows, int64_t n, float* act) {
    NS_TRY
    if (rows <= 0 || n <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    swiglu_k<<<blocks(rows * n), 256, 0, g->q>>>(gu, rows, n, act);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_swiglu_bwd(ns_gpu* g, const float* dact, const float* gu, int64_t rows, int64_t n, float* dgu) {
    NS_TRY
    if (rows <= 0 || n <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    swiglu_bwd_k<<<blocks(rows * n), 256, 0, g->q>>>(dact, gu, rows, n, dgu);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_scale_add(ns_gpu* g, const float* x, const float* y, const float* s, int64_t rows, int64_t c, float* out) {
    NS_TRY
    if (rows <= 0 || c <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    scale_add_k<<<blocks(rows * c), 256, 0, g->q>>>(x, y, s, rows * c, c, out);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_scale(ns_gpu* g, const float* y, const float* s, int64_t rows, int64_t c, float* out) {
    NS_TRY
    if (rows <= 0 || c <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    scale_k<<<blocks(rows * c), 256, 0, g->q>>>(y, s, rows * c, c, out);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_unfold(ns_gpu* g, const float* x, int64_t L, int64_t C, int64_t K, int64_t P, int mode, float* out) {
    NS_TRY
    if (L <= 0 || K <= 0 || P < 0 || P + 1 < K || mode < 0 || mode > 1 || (mode == 1 && P >= L))
        return ns_fail("ns_audio_vxt_fit_unfold: K <= P + 1, mode 0 or 1, a reflection shorter than the signal");
    const int64_t T = L + P - K + 1;
    if (C <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    unfold_k<<<blocks(T * C * K), 256, 0, g->q>>>(x, T, C, K, P, mode, out);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_fold(ns_gpu* g, const float* d, int64_t L, int64_t C, int64_t K, int64_t P, int mode, float* dx) {
    NS_TRY
    if (L <= 0 || K <= 0 || P < 0 || P + 1 < K || mode < 0 || mode > 1 || (mode == 1 && P >= L))
        return ns_fail("ns_audio_vxt_fit_fold: K <= P + 1, mode 0 or 1, a reflection shorter than the signal");
    const int64_t T = L + P - K + 1;
    if (C <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    fold_k<<<blocks(L * C), 256, 0, g->q>>>(d, L, C, K, P, mode, T, dx);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_up_fold(ns_gpu* g, const float* y, int64_t l, int64_t C, int64_t K, int64_t s, float* out) {
    NS_TRY
    if (s <= 0 || K <= 0) return ns_fail("ns_audio_vxt_fit_up_fold: a positive stride and kernel");
    if (l <= 0 || C <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    up_fold_k<<<blocks(s * l * C), 256, 0, g->q>>>(y, l, C, K, s, out);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_up_unfold(ns_gpu* g, const float* dout, int64_t l, int64_t C, int64_t K, int64_t s, float* dy) {
    NS_TRY
    if (s <= 0 || K <= 0) return ns_fail("ns_audio_vxt_fit_up_unfold: a positive stride and kernel");
    if (l <= 0 || C <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    up_unfold_k<<<blocks(l * C * K), 256, 0, g->q>>>(dout, l, C, K, s, dy);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_frames(ns_gpu* g, const float* x, int64_t n, int64_t N, int64_t hop, const float* win, int64_t nf, float* out) {
    NS_TRY
    if (N <= 0 || hop <= 0 || n <= N / 2 || nf <= 0 || (nf - 1) * hop > n) return ns_fail("ns_audio_vxt_fit_frames: a signal longer than half a frame, frames inside it");
    NS_CU(cudaSetDevice(g->dev));
    frames_k<<<blocks(nf * N), 256, 0, g->q>>>(x, n, N, hop, win, nf, out);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_frames_bwd(ns_gpu* g, const float* d, int64_t n, int64_t N, int64_t hop, const float* win, int64_t nf, float* dx, int acc) {
    NS_TRY
    if (N <= 0 || hop <= 0 || n <= N / 2 || nf <= 0 || (nf - 1) * hop > n) return ns_fail("ns_audio_vxt_fit_frames_bwd: a signal longer than half a frame, frames inside it");
    NS_CU(cudaSetDevice(g->dev));
    frames_bwd_k<<<blocks(n), 256, 0, g->q>>>(d, n, N, hop, win, nf, dx, acc);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_mag(ns_gpu* g, const float* re, const float* im, int64_t count, float floor_, float* out) {
    NS_TRY
    if (count <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    mag_k<<<blocks(count), 256, 0, g->q>>>(re, im, count, floor_, out);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_mag_bwd(ns_gpu* g, const float* re, const float* im, const float* dmag, int64_t count, float floor_, float* dre, float* dim) {
    NS_TRY
    if (count <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    mag_bwd_k<<<blocks(count), 256, 0, g->q>>>(re, im, dmag, count, floor_, dre, dim);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_sum(ns_gpu* g, int mode, const float* a, const float* b, int64_t n, float eps, float* out) {
    NS_TRY
    if (mode < 0 || mode > 2) return ns_fail("ns_audio_vxt_fit_sum: mode 0 to 2");
    NS_CU(cudaSetDevice(g->dev));
    sum_k<<<1, SUM_WG, 0, g->q>>>(mode, a, b, n, eps, out);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_grad(ns_gpu* g, int mode, const float* a, const float* b, int64_t n, float eps, float scale, float* d, int acc) {
    NS_TRY
    if (mode < 0 || mode > 2) return ns_fail("ns_audio_vxt_fit_grad: mode 0 to 2");
    if (n <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    grad_k<<<blocks(n), 256, 0, g->q>>>(mode, a, b, n, eps, scale, d, acc);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_log(ns_gpu* g, const float* a, int64_t n, float eps, float* out) {
    NS_TRY
    if (n <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    log_k<<<blocks(n), 256, 0, g->q>>>(a, n, eps, out);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_argmin(ns_gpu* g, const float* d, int64_t ld, int64_t rows, int64_t n, const float* cbn, int32_t* idx) {
    NS_TRY
    if (rows <= 0 || n <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    argmin_k<<<(unsigned) rows, WG, 0, g->q>>>(d, ld, n, cbn, idx);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

}  // extern "C"
