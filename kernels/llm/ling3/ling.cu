// ling.cu: Ling-3.3-flash's compressed sparse attention (ling.h). Plain and exact first: every sum in a fixed order, so a row gives
// the same bits alone and beside others. Origin: nextcuda's glm5next (kernels/llm/glm5next/glm.cu: the latent attention over picked blocks,
// the block keys' ring), changed for Ling: cache rows of halves with a rotated key behind the latent, block keys normed after
// the pooling and rotated; the arithmetic is llama.cpp's (XylolabsInc's fork, branch ling-3.3, 978f60c: src/models/bailingmoe3.cpp,
// src/models/glm5-next.cpp build_kpool_select).
#include "ns.h"
#include "ns_internal.hpp"
#include "ling.h"

#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr int LAT = 512, ROT = 64, ROW = LAT + ROT;   // a cache row's values
constexpr int MAXN = 2560, HG = 4;                    // cells a row reads at most; heads a block of threads

__device__ __forceinline__ int64_t tid() { return (int64_t) blockIdx.x * blockDim.x + threadIdx.x; }
__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.f + __expf(-x)); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
unsigned blocks_for(int64_t n, int64_t per) { return (unsigned) ((n + per - 1) / per); }

// value e of R at position pos, pair i of R / 2 at pos * base^(-i / (R / 2)): a + b in the pair's plane
struct Pair { int a, b; bool second; int i; };
__host__ __device__ __forceinline__ Pair pair_of(int e, int R, bool halves) {
    const int n = R / 2;
    Pair p;
    p.i = halves ? e % n : e >> 1;
    p.second = halves ? e >= n : (e & 1);
    p.a = halves ? p.i : 2 * p.i;
    p.b = halves ? p.i + n : 2 * p.i + 1;
    return p;
}
__device__ __forceinline__ float turned(const float* x, int e, int R, bool halves, int64_t pos, float log_base) {
    const Pair p = pair_of(e, R, halves);
    const float th = (float) pos * expf(-(float) p.i * log_base / (float) (R / 2));
    float s, c;
    sincosf(th, &s, &c);
    const float a = x[p.a], b = x[p.b];
    return p.second ? b * c + a * s : a * c - b * s;
}

// a warp a row: the latent's norm, its 512 values and the rotated 64, as halves
__global__ void __launch_bounds__(256) cache_put_k(const float* kv, const float* w, __half* rows, int64_t T, int64_t pos0, float eps, float log_base, bool halves) {
    const int64_t t = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (t >= T) return;
    const int lane = threadIdx.x & 31;
    const float* x = kv + t * ROW;
    __half* o = rows + t * ROW;
    float s = 0.f;
    for (int c = lane; c < LAT; c += 32) s += x[c] * x[c];
    const float inv = 1.f / sqrtf(warp_sum(s) / (float) LAT + eps);
    for (int c = lane; c < LAT; c += 32) o[c] = __float2half_rn(x[c] * inv * w[c]);
    for (int e = lane; e < ROT; e += 32) o[LAT + e] = __float2half_rn(turned(x + LAT, e, ROT, halves, pos0 + t, log_base));
}

constexpr int QN = 128, QW = QN + ROT;                // a head's query: 128 that go through k_b, 64 rotated

// a warp a (row, head)
__global__ void __launch_bounds__(256) query_k(const float* q, const float* kq, float* out, int64_t T, int64_t H, int64_t pos0, float log_base, bool halves) {
    const int64_t r = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= T * H) return;
    const int lane = threadIdx.x & 31;
    const float* k = kq + r * LAT;
    float* o = out + r * ROW;
    for (int c = lane; c < LAT; c += 32) o[c] = k[c];
    for (int e = lane; e < ROT; e += 32) o[LAT + e] = turned(q + r * QW + QN, e, ROT, halves, pos0 + r / H, log_base);
}

// a thread a pair of values
__global__ void rope_k(float* x, int64_t n, int64_t H, int64_t D, int64_t R, int64_t pos0, float log_base, bool halves) {
    const int64_t i = tid();
    if (i >= n) return;
    const int64_t np = R / 2, v = i / np, t = v / H;
    const int p = (int) (i % np);
    float* a = x + v * D + (halves ? p : 2 * p);
    float* b = halves ? a + np : a + 1;
    const float th = (float) (pos0 + t) * expf(-(float) p * log_base / (float) np);
    float s, c;
    sincosf(th, &s, &c);
    const float va = *a, vb = *b;
    *a = va * c - vb * s;
    *b = vb * c + va * s;
}

// a block of 128 threads a block of positions, a thread a value: the pooled key, its layer norm, the rotary
constexpr int KD = 128;
__global__ void __launch_bounds__(KD) blocks_k(const float* ring, const float* ik, const float* ig, const float* ape, const float* w, const float* b, float* keys,
                                               int64_t pos0, int64_t j0, int R, float eps, float log_base) {
    __shared__ float v[KD], part[2][4];
    const int c = threadIdx.x, warp = c >> 5;
    const int64_t j = j0 + blockIdx.x;
    float lg[4], kv[4], mx = -INFINITY;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int64_t p = 4 * j + m;
        kv[m] = p >= pos0 ? ik[(p - pos0) * KD + c] : ring[(p % 8) * 2 * KD + c];
        lg[m] = (p >= pos0 ? ig[(p - pos0) * KD + c] : ring[(p % 8) * 2 * KD + KD + c]) + ape[m * KD + c];
        mx = fmaxf(mx, lg[m]);
    }
    float s = 0.f, acc = 0.f;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const float e = __expf(lg[m] - mx);
        s += e;
        acc += e * kv[m];
    }
    const float x = acc / s;
    const auto sum = [&](float q, int k) {
        const float a = warp_sum(q);
        if ((c & 31) == 0) part[k][warp] = a;
        __syncthreads();
        return part[k][0] + part[k][1] + part[k][2] + part[k][3];
    };
    const float mean = sum(x, 0) / (float) KD;
    const float var = sum((x - mean) * (x - mean), 1) / (float) KD;
    v[c] = (x - mean) / sqrtf(var + eps) * w[c] + b[c];
    __syncthreads();
    keys[j * KD + c] = c < R ? turned(v, c, R, false, 4 * j, log_base) : v[c];
}
__global__ void ring_k(float* ring, const float* ik, const float* ig, int64_t pos0, int64_t first, int64_t n) {
    const int64_t i = tid();
    if (i >= n * KD) return;
    const int64_t p = first + i / KD, c = i % KD;
    ring[(p % 8) * 2 * KD + c] = ik[(p - pos0) * KD + c];
    ring[(p % 8) * 2 * KD + KD + c] = ig[(p - pos0) * KD + c];
}

// a block a (row, 4 heads), so that a cell read from the cache serves 4: warp w takes cells w, w + 8 ..., a lane 16 of their latent's 512
// values and 2 of the rotated 64. The scores, their softmax, the weighted latents; the warps' sums put together in shared memory
__global__ void __launch_bounds__(256) attend_k(const float* qa, const __half* cache, float* u, int64_t H, int64_t pos0, float scale, const int32_t* sel,
                                                const int32_t* cnt, int64_t K) {
    __shared__ float sc[HG * MAXN];
    __shared__ float red[2][HG][8];
    const int64_t t = blockIdx.x / (H / HG), h0 = (blockIdx.x % (H / HG)) * HG, p = pos0 + t;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int ns = cnt ? cnt[t] : -1;
    const int64_t tail = 4 * ((p + 1) / 4);
    const int n = (int) (ns < 0 ? p + 1 : 4 * (int64_t) ns + (p + 1 - tail));
    const auto cell = [&](int i) {
        const int64_t c = ns < 0 ? i : i < 4 * ns ? 4 * (int64_t) sel[t * K + i / 4] + i % 4 : tail + (i - 4 * ns);
        return cache + c * ROW;
    };
    const auto latent = [&](const __half* row, float (&v)[16]) {
        const uint4* r = (const uint4*) (row + lane * 16);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const uint4 z = r[e];
            const uint32_t x[4] = {z.x, z.y, z.z, z.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                v[8 * e + 2 * k] = __half2float(__ushort_as_half((unsigned short) x[k]));
                v[8 * e + 2 * k + 1] = __half2float(__ushort_as_half((unsigned short) (x[k] >> 16)));
            }
        }
    };
    float a[HG][16], ar[HG][2];
#pragma unroll
    for (int h = 0; h < HG; ++h) {
        const float* r = qa + (t * H + h0 + h) * ROW;
#pragma unroll
        for (int e = 0; e < 16; ++e) a[h][e] = r[lane * 16 + e];
        ar[h][0] = r[LAT + 2 * lane];
        ar[h][1] = r[LAT + 2 * lane + 1];
    }
    float mx[HG], v[16];
#pragma unroll
    for (int h = 0; h < HG; ++h) mx[h] = -INFINITY;
    for (int i = w; i < n; i += 8) {
        const __half* row = cell(i);
        latent(row, v);
        const float r0 = __half2float(row[LAT + 2 * lane]), r1 = __half2float(row[LAT + 2 * lane + 1]);
#pragma unroll
        for (int h = 0; h < HG; ++h) {
            float d = 0.f;
#pragma unroll
            for (int e = 0; e < 16; ++e) d += a[h][e] * v[e];
            d += ar[h][0] * r0 + ar[h][1] * r1;
            d = warp_sum(d) * scale;
            if (lane == 0) sc[h * MAXN + i] = d;
            mx[h] = fmaxf(mx[h], d);
        }
    }
    if (lane == 0)
        for (int h = 0; h < HG; ++h) red[0][h][w] = mx[h];
    __syncthreads();
#pragma unroll
    for (int h = 0; h < HG; ++h) {
        mx[h] = red[0][h][0];
        for (int k = 1; k < 8; ++k) mx[h] = fmaxf(mx[h], red[0][h][k]);
    }
    float sum[HG];
#pragma unroll
    for (int h = 0; h < HG; ++h) {
        sum[h] = 0.f;
#pragma unroll
        for (int e = 0; e < 16; ++e) a[h][e] = 0.f;
    }
    for (int i = w; i < n; i += 8) {
        latent(cell(i), v);
#pragma unroll
        for (int h = 0; h < HG; ++h) {
            const float q = __expf(sc[h * MAXN + i] - mx[h]);
            sum[h] += q;
#pragma unroll
            for (int e = 0; e < 16; ++e) a[h][e] += q * v[e];
        }
    }
    if (lane == 0)
        for (int h = 0; h < HG; ++h) red[1][h][w] = sum[h];
    // the 8 warps' sums by halves, over the scores' memory (read by all now)
#pragma unroll
    for (int k = 4; k > 0; k >>= 1) {
        __syncthreads();
        if (w >= k && w < 2 * k) {
#pragma unroll
            for (int h = 0; h < HG; ++h)
#pragma unroll
                for (int e = 0; e < 16; ++e) sc[((w - k) * HG + h) * LAT + lane * 16 + e] = a[h][e];
        }
        __syncthreads();
        if (w < k) {
#pragma unroll
            for (int h = 0; h < HG; ++h)
#pragma unroll
                for (int e = 0; e < 16; ++e) a[h][e] += sc[(w * HG + h) * LAT + lane * 16 + e];
        }
    }
    if (w == 0) {
#pragma unroll
        for (int h = 0; h < HG; ++h) {
            float s = 0.f;
            for (int k = 0; k < 8; ++k) s += red[1][h][k];
            float* r = u + (t * H + h0 + h) * LAT + lane * 16;
#pragma unroll
            for (int e = 0; e < 16; ++e) r[e] = a[h][e] / s;
        }
    }
}

__global__ void head_gate_k(float* o, const float* gate, int64_t n, int64_t D) {
    const int64_t i = tid();
    if (i < n) o[i] *= sigmoid(gate[i / D]);
}

__global__ void swiglu_k(const float* gate, const float* up, float* out, int64_t n, float c) {
    const int64_t i = tid();
    if (i < n) out[i] = fminf(silu(gate[i]), c) * fminf(fmaxf(up[i], -c), c);
}

}  // namespace

#define LING_BEGIN(empty) NS_TRY NS_CU(cudaSetDevice(g->dev)); if (empty) return 0
#define LING_END NS_LAUNCH_CHECK(); return 0; NS_CATCH

extern "C" {

int64_t ns_llm_ling3_row_bytes(void) { return ROW * 2; }

int ns_llm_ling3_cache_put(ns_gpu* g, const float* kv, const float* w, void* rows, int64_t T, int64_t pos0, float eps, float base, int halves) {
    LING_BEGIN(T <= 0);
    cache_put_k<<<blocks_for(T, 8), 256, 0, g->q>>>(kv, w, (__half*) rows, T, pos0, eps, logf(base), halves != 0);
    LING_END
}

int ns_llm_ling3_query(ns_gpu* g, const float* q, const float* kq, float* out, int64_t T, int64_t H, int64_t pos0, float base, int halves) {
    LING_BEGIN(T <= 0);
    query_k<<<blocks_for(T * H, 8), 256, 0, g->q>>>(q, kq, out, T, H, pos0, logf(base), halves != 0);
    LING_END
}

int ns_llm_ling3_rope(ns_gpu* g, float* x, int64_t T, int64_t H, int64_t D, int64_t R, int64_t pos0, float base, int halves) {
    LING_BEGIN(T <= 0);
    if (R <= 0 || R % 2 || R > D) return ns_fail("ns_llm_ling3_rope: an even number of values, at most a head's");
    const int64_t n = T * H * (R / 2);
    rope_k<<<blocks_for(n, 256), 256, 0, g->q>>>(x, n, H, D, R, pos0, logf(base), halves != 0);
    LING_END
}

int ns_llm_ling3_blocks(ns_gpu* g, float* ring, const float* ik, const float* ig, const float* ape, const float* w, const float* b, float* keys, int64_t pos0,
                        int64_t T, int64_t D, int64_t R, float eps, float base) {
    LING_BEGIN(T <= 0);
    if (D != KD || R > KD || R % 2) return ns_fail("ns_llm_ling3_blocks: keys of 128 values");
    const int64_t j0 = pos0 / 4, n = (pos0 + T) / 4 - j0;
    if (n > 0) {
        blocks_k<<<(unsigned) n, KD, 0, g->q>>>(ring, ik, ig, ape, w, b, keys, pos0, j0, (int) R, eps, logf(base));
        NS_LAUNCH_CHECK();
    }
    const int64_t m = T < 8 ? T : 8;
    ring_k<<<blocks_for(m * KD, 256), 256, 0, g->q>>>(ring, ik, ig, pos0, pos0 + T - m, m);
    LING_END
}

int64_t ns_llm_ling3_attend_max(void) { return MAXN; }

int ns_llm_ling3_attend(ns_gpu* g, const float* q, const void* cache, float* u, int64_t T, int64_t H, int64_t pos0, float scale, const int32_t* sel,
                        const int32_t* cnt, int64_t K) {
    LING_BEGIN(T <= 0);
    if (H % HG) return ns_fail("ns_llm_ling3_attend: the heads must be a multiple of 4");
    if (4 * K + 3 > MAXN || (!cnt && pos0 + T > MAXN)) return ns_fail("ns_llm_ling3_attend: a row reads more than " + std::to_string(MAXN) + " cells");
    attend_k<<<(unsigned) (T * (H / HG)), 256, 0, g->q>>>(q, (const __half*) cache, u, H, pos0, scale, sel, cnt, K);
    LING_END
}

int ns_llm_ling3_head_gate(ns_gpu* g, float* o, const float* gate, int64_t T, int64_t H, int64_t D) {
    LING_BEGIN(T <= 0);
    head_gate_k<<<blocks_for(T * H * D, 256), 256, 0, g->q>>>(o, gate, T * H * D, D);
    LING_END
}

int ns_llm_ling3_swiglu(ns_gpu* g, const float* gate, const float* up, float* out, int64_t n, float c) {
    LING_BEGIN(n <= 0);
    swiglu_k<<<blocks_for(n, 256), 256, 0, g->q>>>(gate, up, out, n, c);
    LING_END
}

}  // extern "C"
