// qls.cu: the qwen35loop silo (silo.h) - the adapter's decode-row products fused: LoRAs that share an input in two
// launches, a cross-pass mixer in two. Copies of ql.cu's row kernels, changed: a block a rank row with K split over its
// threads (the plain path's warp a row left most of the GPU idle for 16 rank rows), then the outputs with the ranks in
// shared memory (a LoRA's: a thread an output row of 16; a mixer's: a warp a column of 128) and the element-wise end in
// them.
#include "ns.h"
#include "ns_internal.hpp"
#include "silo.h"

namespace {

constexpr int WS = 32;
constexpr int ROWS = 8;     // the rows a call takes at most
constexpr int MAXM = 4;     // LoRAs a call
constexpr int MAXR = 32;    // a LoRA's rank at most
constexpr int MAXMR = 256;  // a mixer's rank at most

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// a block's sum of each of T values (every thread gets them); sh [32][ROWS]
template <int T>
__device__ __forceinline__ void block_sums(float (&v)[T], float (*sh)[ROWS]) {
    const int lane = threadIdx.x % WS, w = threadIdx.x / WS, nw = blockDim.x / WS;
#pragma unroll
    for (int t = 0; t < T; ++t) v[t] = warp_sum(v[t]);
    __syncthreads();
    if (lane == 0)
#pragma unroll
        for (int t = 0; t < T; ++t) sh[w][t] = v[t];
    __syncthreads();
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float s = 0.0f;
        for (int i = 0; i < nw; ++i) s += sh[i][t];
        v[t] = s;
    }
}

struct Many {
    const float* a[MAXM];
    const float* b[MAXM];
    float* y[MAXM];
    int64_t n[MAXM];
};

// the ranks: a block a rank row (LoRA j = blockIdx.x / r, row blockIdx.x % r), K over its threads
template <int T>
__global__ void __launch_bounds__(256) lora_mid_k(const float* x, int64_t ldx, Many p, int64_t k, int64_t r, float* mid) {
    __shared__ float sh[32][ROWS];
    const int64_t j = blockIdx.x / r, rr = blockIdx.x % r;
    const float* ar = p.a[j] + rr * k;
    float s[T];
#pragma unroll
    for (int t = 0; t < T; ++t) s[t] = 0.0f;
    for (int64_t i = threadIdx.x; i < k; i += blockDim.x) {
        const float av = ar[i];
#pragma unroll
        for (int t = 0; t < T; ++t) s[t] += av * x[t * ldx + i];
    }
    block_sums<T>(s, sh);
    if (threadIdx.x == 0) {
        const int64_t mr = gridDim.x;
#pragma unroll
        for (int t = 0; t < T; ++t) mid[t * mr + blockIdx.x] = s[t];
    }
}

// the outputs: a thread an output row of one of the LoRAs (theirs one after the other), every row of x
template <int T>
__global__ void __launch_bounds__(256) lora_out_k(Many p, int m, int64_t r, const float* mid) {
    __shared__ float ms[ROWS * MAXM * MAXR];
    const int64_t mr = m * r;
    for (int i = threadIdx.x; i < T * mr; i += blockDim.x) ms[i] = mid[i];
    __syncthreads();
    int64_t o = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    int j = 0;
    while (j < m && o >= p.n[j]) o -= p.n[j++];
    if (j >= m) return;
    const float* br = p.b[j] + o * r;
    float s[T];
#pragma unroll
    for (int t = 0; t < T; ++t) s[t] = 0.0f;
    for (int64_t q = 0; q < r; ++q) {
        const float bv = br[q];
#pragma unroll
        for (int t = 0; t < T; ++t) s[t] += bv * ms[t * mr + j * r + q];
    }
    float* y = p.y[j];
    const int64_t n = p.n[j];
#pragma unroll
    for (int t = 0; t < T; ++t) y[t * n + o] += s[t];
}

// the mixer's ranks: a block a rank row; each row's 1 / rms(prev) from its own sums, w folded into A's row
template <int T>
__global__ void __launch_bounds__(256) mixer_mid_k(const float* prev, const float* w, const float* a, int64_t n, int64_t r, float eps, float* mid) {
    __shared__ float sh[32][ROWS];
    const float* ar = a + (int64_t) blockIdx.x * n;
    float s[T], q[T];
#pragma unroll
    for (int t = 0; t < T; ++t) s[t] = q[t] = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        const float aw = ar[i] * w[i];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float pv = prev[t * n + i];
            s[t] += aw * pv;
            q[t] += pv * pv;
        }
    }
    block_sums<T>(s, sh);
    block_sums<T>(q, sh);
    if (threadIdx.x == 0)
#pragma unroll
        for (int t = 0; t < T; ++t) mid[t * r + blockIdx.x] = s[t] * rsqrtf(q[t] / (float) n + eps);
}

// the mixer's end: a warp an output column (B's row read once, across the lanes), x += dk x + gam (B . mid)
template <int T>
__global__ void __launch_bounds__(256) mixer_out_k(float* x, const float* b, const float* dk, const float* gam, const float* mid, int64_t n, int64_t r) {
    __shared__ float ms[ROWS * MAXMR];
    for (int i = threadIdx.x; i < T * r; i += blockDim.x) ms[i] = mid[i];
    __syncthreads();
    const int lane = threadIdx.x % WS;
    const int64_t c = (int64_t) blockIdx.x * (blockDim.x / WS) + threadIdx.x / WS;
    if (c >= n) return;
    const float* br = b + c * r;
    float s[T];
#pragma unroll
    for (int t = 0; t < T; ++t) s[t] = 0.0f;
    for (int64_t q = lane; q < r; q += WS) {
        const float bv = br[q];
#pragma unroll
        for (int t = 0; t < T; ++t) s[t] += bv * ms[t * r + q];
    }
#pragma unroll
    for (int t = 0; t < T; ++t) s[t] = warp_sum(s[t]);
    if (lane == 0) {
        const float d = dk[c], gm = gam[c];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float xv = x[t * n + c];
            x[t * n + c] = xv + d * xv + gm * s[t];
        }
    }
}

}  // namespace

extern "C" {

int64_t ns_qls_rows_max(void) {
    return ROWS;
}

int ns_qls_lora_many(ns_gpu* g, int m, const float* x, int64_t ldx, const float* const* a, const float* const* b, float* const* y, const int64_t* n,
                     int64_t T, int64_t k, int64_t r, float* mid) {
    NS_TRY
    if (T <= 0 || m <= 0) return 0;
    if (T > ROWS || m > MAXM || r <= 0 || r > MAXR) return ns_fail("ns_qls_lora_many: at most 8 rows, 4 LoRAs of rank 32");
    NS_CU(cudaSetDevice(g->dev));
    Many p{};
    int64_t total = 0;
    for (int j = 0; j < m; ++j) {
        p.a[j] = a[j];
        p.b[j] = b[j];
        p.y[j] = y[j];
        p.n[j] = n[j];
        total += n[j];
    }
    const unsigned outs = (unsigned) ((total + 255) / 256);
    switch (T) {
#define ROW(t) case t: \
        lora_mid_k<t><<<(unsigned) (m * r), 256, 0, g->q>>>(x, ldx, p, k, r, mid); \
        NS_LAUNCH_CHECK(); \
        lora_out_k<t><<<outs, 256, 0, g->q>>>(p, m, r, mid); \
        break;
        ROW(1) ROW(2) ROW(3) ROW(4) ROW(5) ROW(6) ROW(7) ROW(8)
#undef ROW
    }
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_qls_mixer(ns_gpu* g, float* x, const float* prev, const float* w, const float* a, const float* b, const float* dk, const float* gam, int64_t T,
                 int64_t n, int64_t r, float eps, float* mid) {
    NS_TRY
    if (T <= 0) return 0;
    if (T > ROWS || r <= 0 || r > MAXMR) return ns_fail("ns_qls_mixer: at most 8 rows and rank 256");
    NS_CU(cudaSetDevice(g->dev));
    const unsigned outs = (unsigned) ((n + 7) / 8);
    switch (T) {
#define ROW(t) case t: \
        mixer_mid_k<t><<<(unsigned) r, 256, 0, g->q>>>(prev, w, a, n, r, eps, mid); \
        NS_LAUNCH_CHECK(); \
        mixer_out_k<t><<<outs, 256, 0, g->q>>>(x, b, dk, gam, mid, n, r); \
        break;
        ROW(1) ROW(2) ROW(3) ROW(4) ROW(5) ROW(6) ROW(7) ROW(8)
#undef ROW
    }
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

}  // extern "C"
