// ergo_kv.cu: the Ergo engine's smaller key / value caches (ergo.h, NS_ERGO_KV): the ring of ns_llm_ergo_kv_store and the
// attention of ns_llm_ergo_attn with each of the keys and the values in one of four forms, a head's row of D = 128 at a time:
//   0 half       256 bytes: the f16 cache (the same values as ns_llm_ergo_kv_store's)
//   1 q8_0       136 bytes: 128 int8, then 4 half scales, one for each 32 (llama.cpp's cache type q8_0: d = max|x| / 127)
//   2 turbo4      68 bytes: 64 bytes of 4-bit indices (two a byte, the lower first), then a float scale
//   3 turbo3      52 bytes: 32 bytes of the indices' low 2 bits (four a byte), 16 of their third bit (eight a byte), a float scale
//   4 turbo5      84 bytes: 64 bytes of the low 4 bits (as turbo4), 16 of the fifth (eight a byte), a float scale
//   5 turbo6     100 bytes: 64 bytes of the low 4 bits, 32 of the top 2 (four a byte), a float scale
// turbo (after TurboQuant, Zandieh et al., ICLR 2026, the scalar MSE stage without the 1-bit residual): the row turned by a fixed
// orthogonal matrix, R x = H (s * x) / sqrt(128) (H the 128-point Walsh-Hadamard matrix, s fixed random signs), which spreads
// its energy so that each coordinate is near a normal of variance |x|^2 / 128; each coordinate then the nearest of the 16 (8)
// Lloyd-Max points of that distribution, and one scale a row that gives the row back its norm ("norm correction"). Attention
// turns the queries by R too (q . k = Rq . Rk) and the values' weighted sum back by R^T. nextcuda's own.
#include "ns.h"
#include "ns_internal.hpp"
#include "ergo.h"

#include <cuda_fp16.h>
#include <cmath>
#include <string>

namespace {

constexpr int D = 128;
enum { F16 = 0, Q8 = 1, T4 = 2, T3 = 3, T5 = 4, T6 = 5, LAST = T6 };

__host__ __device__ constexpr int row_bytes(int t) {
    return t == F16 ? 2 * D : t == Q8 ? D + 8 : t == T4 ? D / 2 + 4 : t == T3 ? D / 4 + D / 8 + 4 : t == T5 ? D / 2 + D / 8 + 4 : D / 2 + D / 4 + 4;
}
__host__ __device__ constexpr int points(int t) { return t == T3 ? 8 : t == T4 ? 16 : t == T5 ? 32 : t == T6 ? 64 : 0; }

// the signs of R: bit i set, coordinate i negated
__constant__ uint32_t SIGNS[4] = {0x9b8b425au, 0x16fb6803u, 0x890f6f48u, 0xf450609eu};
// Lloyd-Max points of sqrt(128) times one coordinate of a random unit vector in 128 dimensions (kv/lloyd.py), ascending;
// mean squared error a coordinate 0.0093 (16 points) and 0.0340 (8)
__constant__ float CB4[16] = {-2.6900316f, -2.0472931f, -1.6058309f, -1.2492916f, -0.9385149f, -0.6547967f, -0.3871726f, -0.1281524f,
                              0.1281524f, 0.3871726f, 0.6547967f, 0.9385149f, 1.2492916f, 1.6058309f, 2.0472931f, 2.6900316f};
__constant__ float CB3[8] = {-2.1318416f, -1.3369901f, -0.7536271f, -0.2445359f, 0.2445359f, 0.7536271f, 1.3369901f, 2.1318416f};
// (kv/lloyd2.py) mean squared error a coordinate 0.00245 (32) and 0.00063 (64)
__constant__ float CB5[32] = {-3.1886464f, -2.6466291f, -2.2871696f, -2.0068027f, -1.7712023f, -1.5644225f, -1.3776537f, -1.2054661f, -1.0442318f, -0.8913663f,
                              -0.7449498f, -0.6034916f, -0.4658002f, -0.3308737f, -0.1978197f, -0.0658280f, 0.0658280f, 0.1978197f, 0.3308737f, 0.4658002f,
                              0.6034916f, 0.7449498f, 0.8913663f, 1.0442318f, 1.2054661f, 1.3776537f, 1.5644225f, 1.7712023f, 2.0068027f, 2.2871696f,
                              2.6466291f, 3.1886464f};
__constant__ float CB6[64] = {-3.6400673f, -3.1704908f, -2.8656288f, -2.6323845f, -2.4399886f, -2.2741865f, -2.1271534f, -1.9941240f, -1.8719302f, -1.7583448f,
                              -1.6517823f, -1.5510566f, -1.4552267f, -1.3635429f, -1.2754218f, -1.1903883f, -1.1080231f, -1.0279623f, -0.9499268f, -0.8736629f,
                              -0.7989472f, -0.7255821f, -0.6533713f, -0.5821745f, -0.5118506f, -0.4422592f, -0.3732875f, -0.3048229f, -0.2367527f, -0.1689643f,
                              -0.1013448f, -0.0337816f, 0.0337816f, 0.1013448f, 0.1689643f, 0.2367527f, 0.3048229f, 0.3732875f, 0.4422592f, 0.5118506f,
                              0.5821745f, 0.6533713f, 0.7255821f, 0.7989472f, 0.8736629f, 0.9499268f, 1.0279623f, 1.1080231f, 1.1903883f, 1.2754218f,
                              1.3635429f, 1.4552267f, 1.5510566f, 1.6517823f, 1.7583448f, 1.8719302f, 1.9941240f, 2.1271534f, 2.2741865f, 2.4399886f,
                              2.6323845f, 2.8656288f, 3.1704908f, 3.6400673f};
__device__ __forceinline__ const float* codebook(int t) { return t == T3 ? CB3 : t == T4 ? CB4 : t == T5 ? CB5 : CB6; }

__device__ __forceinline__ float sgn(int i) { return (SIGNS[i >> 5] >> (i & 31)) & 1 ? -1.f : 1.f; }

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// n vectors of 128 in shared memory x [n][128], each times the Walsh-Hadamard matrix (unnormalized), by `threads` threads
__device__ __forceinline__ void fwht(float* x, int n, int threads) {
    for (int len = 1; len < D; len <<= 1) {
        for (int b = threadIdx.x; b < n * D / 2; b += threads) {
            const int v = b / (D / 2), p = b % (D / 2);
            const int lo = v * D + (p / len) * 2 * len + p % len, hi = lo + len;
            const float a = x[lo], c = x[hi];
            x[lo] = a + c;
            x[hi] = a - c;
        }
        __syncthreads();
    }
}

// One row of a head (x: thread i's coordinate, 128 threads) into its form at `row`. sh: 128 floats + 8 of shared memory
template<int T>
__device__ void put_row(float x, uint8_t* row, float* sh, int* ix) {
    const int i = threadIdx.x, lane = i & 31, w = i >> 5;
    if constexpr (T == F16) {
        ((__half*) row)[i] = __float2half_rn(x);
    } else if constexpr (T == Q8) {
        const float amax = warp_max(fabsf(x)), d = amax / 127.f, id = d != 0.f ? 1.f / d : 0.f;
        ((int8_t*) row)[i] = (int8_t) roundf(x * id);
        if (lane == 0) ((__half*) (row + D))[w] = __float2half_rn(d);
    } else {
        constexpr int K = points(T);
        const float* cb = codebook(T);
        sh[i] = x * sgn(i);
        __syncthreads();
        fwht(sh, 1, D);
        const float y = sh[i] * 0.08838834764831845f;   // / sqrt(128)
        float* red = sh + D;
        float s = warp_sum(y * y);
        if (lane == 0) red[w] = s;
        __syncthreads();
        const float n = sqrtf(red[0] + red[1] + red[2] + red[3]);
        const float u = n > 0.f ? y * (11.313708498984761f / n) : 0.f;   // sqrt(128) / n
        int k = 0;
#pragma unroll
        for (int j = 0; j < K - 1; ++j) k += u > 0.5f * (cb[j] + cb[j + 1]);
        const float c = cb[k];
        __syncthreads();
        s = warp_sum(c * c);
        if (lane == 0) red[w] = s;
        ix[i] = k;
        __syncthreads();
        if constexpr (T == T4 || T == T5 || T == T6) {
            if (i < D / 2) row[i] = (uint8_t) ((ix[2 * i] & 15) | (ix[2 * i + 1] & 15) << 4);
            if constexpr (T == T5) {
                if (i >= D / 2 && i < D / 2 + D / 8) {
                    const int b = i - D / 2;
                    uint8_t h = 0;
                    for (int j = 0; j < 8; ++j) h |= (uint8_t) (ix[8 * b + j] >> 4 & 1) << j;
                    row[i] = h;
                }
            } else if constexpr (T == T6) {
                if (i >= D / 2 && i < D / 2 + D / 4) {
                    const int b = i - D / 2;
                    row[i] = (uint8_t) ((ix[4 * b] >> 4) | (ix[4 * b + 1] >> 4) << 2 | (ix[4 * b + 2] >> 4) << 4 | (ix[4 * b + 3] >> 4) << 6);
                }
            }
        } else {
            if (i < D / 4) row[i] = (uint8_t) ((ix[4 * i] & 3) | (ix[4 * i + 1] & 3) << 2 | (ix[4 * i + 2] & 3) << 4 | (ix[4 * i + 3] & 3) << 6);
            else if (i < D / 4 + D / 8) {
                const int b = i - D / 4;
                uint8_t h = 0;
                for (int j = 0; j < 8; ++j) h |= (uint8_t) (ix[8 * b + j] >> 2 & 1) << j;
                row[i] = h;
            }
        }
        if (i == 0) {
            const float cn = sqrtf(red[0] + red[1] + red[2] + red[3]);
            *(float*) (row + row_bytes(T) - 4) = cn > 0.f ? n / cn : 0.f;
        }
        __syncthreads();
    }
}

template<int KT, int VT>
__global__ void __launch_bounds__(D) store_k(const float* k, int64_t ks, const float* v, int64_t vs, int Hkv, int64_t cap, int64_t p0, uint8_t* ko, uint8_t* vo,
                                             const float* kmu) {
    __shared__ float sh[D + 8];
    __shared__ int ix[D];
    const int64_t t = blockIdx.x / Hkv, h = blockIdx.x % Hkv;
    const int64_t slot = h * cap + (p0 + t) % cap;
    put_row<KT>(k[t * ks + h * D + threadIdx.x] - (kmu ? kmu[h * D + threadIdx.x] : 0.f), ko + slot * row_bytes(KT), sh, ix);
    __syncthreads();
    put_row<VT>(v[t * vs + h * D + threadIdx.x], vo + slot * row_bytes(VT), sh, ix);
}

// a value's coordinate `dim` of a row in form T
template<int T>
__device__ __forceinline__ float get(const uint8_t* row, int dim, const float* cb) {
    if constexpr (T == F16) return __half2float(((const __half*) row)[dim]);
    else if constexpr (T == Q8) return (float) ((const int8_t*) row)[dim] * __half2float(((const __half*) (row + D))[dim >> 5]);
    else if constexpr (T == T4) return cb[row[dim >> 1] >> ((dim & 1) * 4) & 15] * *(const float*) (row + D / 2);
    else if constexpr (T == T5)
        return cb[(row[dim >> 1] >> ((dim & 1) * 4) & 15) | (row[D / 2 + (dim >> 3)] >> (dim & 7) & 1) << 4] * *(const float*) (row + D / 2 + D / 8);
    else if constexpr (T == T6)
        return cb[(row[dim >> 1] >> ((dim & 1) * 4) & 15) | (row[D / 2 + (dim >> 2)] >> ((dim & 3) * 2) & 3) << 4] * *(const float*) (row + D / 2 + D / 4);
    else return cb[(row[dim >> 2] >> ((dim & 3) * 2) & 3) | (row[D / 4 + (dim >> 3)] >> (dim & 7) & 1) << 2] * *(const float*) (row + D / 4 + D / 8);
}

// s[h] += the key row's dot product with each of the HQ queries qv (shared, turned already for a turbo form)
template<int T, int HQ>
__device__ __forceinline__ void dot(const uint8_t* kr, const float (*qv)[D], const float* cb, float* s) {
    if constexpr (T == F16) {
        const uint4* r = (const uint4*) kr;
        for (int b = 0; b < D / 8; ++b) {
            const uint4 w = r[b];
            const float2 k0 = __half22float2(*(const __half2*) &w.x), k1 = __half22float2(*(const __half2*) &w.y);
            const float2 k2 = __half22float2(*(const __half2*) &w.z), k3 = __half22float2(*(const __half2*) &w.w);
#pragma unroll
            for (int h = 0; h < HQ; ++h) {
                const float* y = qv[h] + 8 * b;
                s[h] += k0.x * y[0] + k0.y * y[1] + k1.x * y[2] + k1.y * y[3] + k2.x * y[4] + k2.y * y[5] + k3.x * y[6] + k3.y * y[7];
            }
        }
    } else if constexpr (T == Q8) {
        const uint2* r = (const uint2*) kr;
        for (int b = 0; b < D / 32; ++b) {
            float p[HQ];
#pragma unroll
            for (int h = 0; h < HQ; ++h) p[h] = 0.f;
            for (int c = 0; c < 4; ++c) {
                const uint2 w = r[b * 4 + c];
                float x[8];
#pragma unroll
                for (int j = 0; j < 4; ++j) x[j] = (float) (int8_t) (w.x >> 8 * j), x[4 + j] = (float) (int8_t) (w.y >> 8 * j);
#pragma unroll
                for (int h = 0; h < HQ; ++h) {
                    const float* y = qv[h] + 32 * b + 8 * c;
                    p[h] += x[0] * y[0] + x[1] * y[1] + x[2] * y[2] + x[3] * y[3] + x[4] * y[4] + x[5] * y[5] + x[6] * y[6] + x[7] * y[7];
                }
            }
            const float d = __half2float(((const __half*) (kr + D))[b]);
#pragma unroll
            for (int h = 0; h < HQ; ++h) s[h] += d * p[h];
        }
    } else {
        float p[HQ];
#pragma unroll
        for (int h = 0; h < HQ; ++h) p[h] = 0.f;
        if constexpr (T == T4 || T == T5 || T == T6) {
            const uint32_t* r = (const uint32_t*) kr;
            for (int b = 0; b < D / 8; ++b) {
                const uint32_t w = r[b];
                // the high bits of these 8: one byte (turbo5) or two (turbo6) of the plane after the nibbles
                const uint32_t u = T == T5 ? kr[D / 2 + b] : T == T6 ? (uint32_t) kr[D / 2 + 2 * b] | (uint32_t) kr[D / 2 + 2 * b + 1] << 8 : 0u;
                float x[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) x[j] = cb[(w >> 4 * j & 15) | (T == T5 ? (u >> j & 1) << 4 : T == T6 ? (u >> 2 * j & 3) << 4 : 0)];
#pragma unroll
                for (int h = 0; h < HQ; ++h) {
                    const float* y = qv[h] + 8 * b;
                    p[h] += x[0] * y[0] + x[1] * y[1] + x[2] * y[2] + x[3] * y[3] + x[4] * y[4] + x[5] * y[5] + x[6] * y[6] + x[7] * y[7];
                }
            }
        } else {
            const uint32_t* lo = (const uint32_t*) kr;
            const uint32_t* hi = (const uint32_t*) (kr + D / 4);
            for (int b = 0; b < D / 16; ++b) {
                const uint32_t w = lo[b], u = hi[b >> 1] >> (b & 1) * 16;
                float x[16];
#pragma unroll
                for (int j = 0; j < 16; ++j) x[j] = cb[(w >> 2 * j & 3) | (u >> j & 1) << 2];
#pragma unroll
                for (int h = 0; h < HQ; ++h) {
                    const float* y = qv[h] + 16 * b;
                    float a = 0.f;
#pragma unroll
                    for (int j = 0; j < 16; ++j) a += x[j] * y[j];
                    p[h] += a;
                }
            }
        }
        const float a = *(const float*) (kr + row_bytes(T) - 4);
#pragma unroll
        for (int h = 0; h < HQ; ++h) s[h] += a * p[h];
    }
}

// ns_llm_ergo_attn's kernel (ergo.cu's attn_k) with the keys and the values in forms KT and VT
constexpr int CH = 256;
template<int HQ, int KT, int VT>
__global__ void __launch_bounds__(CH) attn_q(const float* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc, int Hkv, int64_t cap,
                                             int64_t p0, int64_t window, float* __restrict__ out) {
    __shared__ float qv[HQ][D];
    __shared__ float sc[HQ][CH];
    __shared__ float red[HQ][CH / 32];
    __shared__ float part[HQ][D];
    __shared__ float kcb[64], vcb[64];
    const int64_t r = blockIdx.x / Hkv, hk = blockIdx.x % Hkv;
    const int64_t p = p0 + r, lo = window > 0 && p - window + 1 > 0 ? p - window + 1 : 0;
    const int me = threadIdx.x, lane = me & 31, wp = me >> 5, dim = me % D, grp = me / D;
    const float* qr = q + (r * Hkv + hk) * HQ * D;
    const float scale = 1.f / sqrtf((float) D);
    if (me < 64) {
        kcb[me] = KT >= T4 ? codebook(KT)[me % (points(KT) > 0 ? points(KT) : 1)] : 0.f;
        vcb[me] = VT >= T4 ? codebook(VT)[me % (points(VT) > 0 ? points(VT) : 1)] : 0.f;
    }
    for (int i = me; i < HQ * D; i += CH) qv[0][i] = qr[i] * scale * (KT >= T4 ? sgn(i % D) : 1.f);
    __syncthreads();
    if constexpr (KT >= T4) {
        fwht(qv[0], HQ, CH);
        for (int i = me; i < HQ * D; i += CH) qv[0][i] *= 0.08838834764831845f;
        __syncthreads();
    }
    const uint8_t* kb = kc + hk * cap * row_bytes(KT);
    const uint8_t* vb = vc + hk * cap * row_bytes(VT);
    float mx[HQ], sum[HQ], acc[HQ];
#pragma unroll
    for (int h = 0; h < HQ; ++h) mx[h] = -INFINITY, sum[h] = 0.f, acc[h] = 0.f;
    for (int64_t j0 = lo; j0 <= p; j0 += CH) {
        const int n = (int) (p - j0 + 1 < CH ? p - j0 + 1 : CH);
        float s[HQ];
#pragma unroll
        for (int h = 0; h < HQ; ++h) s[h] = me < n ? 0.f : -INFINITY;
        if (me < n) dot<KT, HQ>(kb + ((j0 + me) % cap) * row_bytes(KT), qv, kcb, s);
#pragma unroll
        for (int h = 0; h < HQ; ++h) {
            const float m = warp_max(s[h]);
            if (lane == 0) red[h][wp] = m;
        }
        __syncthreads();
        float nm[HQ];
#pragma unroll
        for (int h = 0; h < HQ; ++h) {
            nm[h] = mx[h];
            for (int i = 0; i < CH / 32; ++i) nm[h] = fmaxf(nm[h], red[h][i]);
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < HQ; ++h) {
            const float f = __expf(mx[h] - nm[h]);
            sum[h] *= f;
            acc[h] *= f;
            mx[h] = nm[h];
            const float e = me < n ? __expf(s[h] - nm[h]) : 0.f;
            sc[h][me] = e;
            const float w = warp_sum(e);
            if (lane == 0) red[h][wp] = w;
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < HQ; ++h)
            for (int i = 0; i < CH / 32; ++i) sum[h] += red[h][i];
        for (int j = grp; j < n; j += CH / D) {
            const float v = get<VT>(vb + ((j0 + j) % cap) * row_bytes(VT), dim, vcb);
#pragma unroll
            for (int h = 0; h < HQ; ++h) acc[h] += sc[h][j] * v;
        }
        __syncthreads();
    }
    if (grp == 1)
#pragma unroll
        for (int h = 0; h < HQ; ++h) part[h][dim] = acc[h];
    __syncthreads();
    float* o = out + (r * Hkv + hk) * HQ * D;
    if constexpr (VT >= T4) {
        // the weighted sum is in the turned basis: back by R^T = diag(s) H / sqrt(128)
        if (grp == 0)
#pragma unroll
            for (int h = 0; h < HQ; ++h) part[h][dim] = (acc[h] + part[h][dim]) / sum[h];
        __syncthreads();
        fwht(part[0], HQ, CH);
        for (int i = me; i < HQ * D; i += CH) o[i] = part[0][i] * 0.08838834764831845f * sgn(i % D);
    } else if (grp == 0) {
#pragma unroll
        for (int h = 0; h < HQ; ++h) o[h * D + dim] = (acc[h] + part[h][dim]) / sum[h];
    }
}

unsigned blocks(int64_t n) { return (unsigned) n; }

template<int KT>
void store_v(int vt, dim3 gr, cudaStream_t s, const float* k, int64_t ks, const float* v, int64_t vs, int Hkv, int64_t cap, int64_t p0, uint8_t* ko, uint8_t* vo,
             const float* mu) {
    switch (vt) {
        case F16: store_k<KT, F16><<<gr, D, 0, s>>>(k, ks, v, vs, Hkv, cap, p0, ko, vo, mu); break;
        case Q8: store_k<KT, Q8><<<gr, D, 0, s>>>(k, ks, v, vs, Hkv, cap, p0, ko, vo, mu); break;
        case T4: store_k<KT, T4><<<gr, D, 0, s>>>(k, ks, v, vs, Hkv, cap, p0, ko, vo, mu); break;
        case T3: store_k<KT, T3><<<gr, D, 0, s>>>(k, ks, v, vs, Hkv, cap, p0, ko, vo, mu); break;
        case T5: store_k<KT, T5><<<gr, D, 0, s>>>(k, ks, v, vs, Hkv, cap, p0, ko, vo, mu); break;
        default: store_k<KT, T6><<<gr, D, 0, s>>>(k, ks, v, vs, Hkv, cap, p0, ko, vo, mu); break;
    }
}

// mu [h][c] = the mean over the T rows of k [t][h][c] (ks floats apart)
__global__ void mean_k(const float* k, int64_t ks, int64_t T, int Hkv, float* mu) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Hkv * D) return;
    float s = 0.f;
    for (int64_t t = 0; t < T; ++t) s += k[t * ks + i];
    mu[i] = s / (float) T;
}

template<int KT>
void attn_v(int vt, dim3 gr, cudaStream_t s, const float* q, const uint8_t* kc, const uint8_t* vc, int Hkv, int64_t cap, int64_t p0, int64_t window, float* out) {
    switch (vt) {
        case F16: attn_q<8, KT, F16><<<gr, CH, 0, s>>>(q, kc, vc, Hkv, cap, p0, window, out); break;
        case Q8: attn_q<8, KT, Q8><<<gr, CH, 0, s>>>(q, kc, vc, Hkv, cap, p0, window, out); break;
        case T4: attn_q<8, KT, T4><<<gr, CH, 0, s>>>(q, kc, vc, Hkv, cap, p0, window, out); break;
        case T3: attn_q<8, KT, T3><<<gr, CH, 0, s>>>(q, kc, vc, Hkv, cap, p0, window, out); break;
        case T5: attn_q<8, KT, T5><<<gr, CH, 0, s>>>(q, kc, vc, Hkv, cap, p0, window, out); break;
        default: attn_q<8, KT, T6><<<gr, CH, 0, s>>>(q, kc, vc, Hkv, cap, p0, window, out); break;
    }
}

}  // namespace

extern "C" {

int64_t ns_llm_ergo_kv_row_bytes(int type, int64_t d) {
    if (d != D || type < F16 || type > LAST) return -1;
    return row_bytes(type);
}

int ns_llm_ergo_kv_store_q(ns_gpu* g, int kt, int vt, const float* k, int64_t ks, const float* v, int64_t vs, int64_t T, int64_t Hkv, int64_t d, int64_t cap,
                           int64_t p0, void* kc, void* vc, const float* kmu) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 0) return 0;
    if (d != D || kt < F16 || kt > LAST || vt < F16 || vt > LAST) return ns_fail("ns_llm_ergo_kv_store_q: heads of 128, forms 0 to 5");
    if (T > cap) return ns_fail("ns_llm_ergo_kv_store_q: more rows than the cache has slots");
    const dim3 gr(blocks(T * Hkv));
    auto* ko = (uint8_t*) kc;
    auto* vo = (uint8_t*) vc;
    switch (kt) {
        case F16: store_v<F16>(vt, gr, g->q, k, ks, v, vs, (int) Hkv, cap, p0, ko, vo, kmu); break;
        case Q8: store_v<Q8>(vt, gr, g->q, k, ks, v, vs, (int) Hkv, cap, p0, ko, vo, kmu); break;
        case T4: store_v<T4>(vt, gr, g->q, k, ks, v, vs, (int) Hkv, cap, p0, ko, vo, kmu); break;
        case T3: store_v<T3>(vt, gr, g->q, k, ks, v, vs, (int) Hkv, cap, p0, ko, vo, kmu); break;
        case T5: store_v<T5>(vt, gr, g->q, k, ks, v, vs, (int) Hkv, cap, p0, ko, vo, kmu); break;
        default: store_v<T6>(vt, gr, g->q, k, ks, v, vs, (int) Hkv, cap, p0, ko, vo, kmu); break;
    }
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_ergo_kv_mean(ns_gpu* g, const float* k, int64_t ks, int64_t T, int64_t Hkv, int64_t d, float* mu) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (d != D || T <= 0) return ns_fail("ns_llm_ergo_kv_mean: heads of 128, a row at least");
    mean_k<<<(unsigned) ((Hkv * D + 127) / 128), 128, 0, g->q>>>(k, ks, T, (int) Hkv, mu);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_ergo_attn_q(ns_gpu* g, int kt, int vt, const float* q, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t d, int64_t cap,
                       int64_t p0, int64_t window, float* out) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 0) return 0;
    if (d != D || Hq != 8 * Hkv) return ns_fail("ns_llm_ergo_attn_q: heads of 128, 8 query heads a key head");
    if (kt < F16 || kt > LAST || vt < F16 || vt > LAST) return ns_fail("ns_llm_ergo_attn_q: forms 0 to 5");
    const int64_t lo = window > 0 && p0 - window + 1 > 0 ? p0 - window + 1 : 0;
    if (p0 + T - lo > cap) return ns_fail("ns_llm_ergo_attn_q: the cache has " + std::to_string(cap) + " slots for " + std::to_string(p0 + T - lo) + " keys");
    const dim3 gr(blocks(T * Hkv));
    auto* kb = (const uint8_t*) kc;
    auto* vb = (const uint8_t*) vc;
    switch (kt) {
        case F16: attn_v<F16>(vt, gr, g->q, q, kb, vb, (int) Hkv, cap, p0, window, out); break;
        case Q8: attn_v<Q8>(vt, gr, g->q, q, kb, vb, (int) Hkv, cap, p0, window, out); break;
        case T4: attn_v<T4>(vt, gr, g->q, q, kb, vb, (int) Hkv, cap, p0, window, out); break;
        case T3: attn_v<T3>(vt, gr, g->q, q, kb, vb, (int) Hkv, cap, p0, window, out); break;
        case T5: attn_v<T5>(vt, gr, g->q, q, kb, vb, (int) Hkv, cap, p0, window, out); break;
        default: attn_v<T6>(vt, gr, g->q, q, kb, vb, (int) Hkv, cap, p0, window, out); break;
    }
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

}  // extern "C"
