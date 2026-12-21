// attn.cu: the nemotronh silo's attention (silo.h: ns_nhs_attn) - flash attention in float32 for any number of keys.
// A block (256 threads) a (row, key head, split): the G query heads that share the key head (16 for Cascade-3's 32 over
// 2) read each key and value once; keys and values in tiles of 32 through shared memory; a thread two (head, key) scores
// a tile, the softmax kept online per head (its max and sum), a thread eight (head, dim) outputs. The splits' partial
// results (max, sum, unnormalized output) merged by a second kernel; a split with no keys a row may see adds nothing.
#include "ns.h"
#include "ns_internal.hpp"
#include "silo.h"

#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr int D = 128, KT = 32, NT = 256, GMAX = 16;

__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// part [T][Hq][splits][D + 2]: the split's output (not divided by the sum), then its max and sum
template <int G>
__global__ void __launch_bounds__(NT) attn_part_k(const float* __restrict__ q, int64_t qs, const __half* __restrict__ kc, const __half* __restrict__ vc,
                                                  int64_t Hq, int64_t Hkv, int64_t cap, int64_t p0, int64_t splits, int64_t per, float* __restrict__ part) {
    __shared__ float qsh[G][D + 1];
    // (a row 65 words: the score loop's 32 keys at one dim fall in 32 banks)
    __shared__ __half2 ksh[KT][D / 2 + 1];
    __shared__ __half2 vsh[KT][D / 2 + 1];
    __shared__ float p[G][KT + 1];
    __shared__ float mrow[G], lrow[G], fac[G];
    const int64_t sp = blockIdx.y;
    const int64_t r = blockIdx.x / Hkv, hk = blockIdx.x % Hkv;
    const int tid = threadIdx.x;
    const int64_t kv = p0 + r + 1;                       // the keys row r sees
    const int64_t j0 = sp * per, j1 = min(kv, j0 + per);
    const float scale = rsqrtf((float) D);
    for (int i = tid; i < G * D; i += NT) {
        const int h = i / D, d = i % D;
        qsh[h][d] = q[r * qs + (hk * G + h) * D + d] * scale;
    }
    if (tid < G) {
        mrow[tid] = -INFINITY;
        lrow[tid] = 0.0f;
    }
    // a thread's outputs: head oh, dims od .. od + 8 * 16 step 16 (eight)
    constexpr int OPT = G * D / NT;                      // outputs a thread (8 for G 16)
    float acc[OPT];
#pragma unroll
    for (int i = 0; i < OPT; ++i) acc[i] = 0.0f;
    const __half* kb = kc + hk * cap * D;
    const __half* vb = vc + hk * cap * D;
    for (int64_t t0 = j0; t0 < j1; t0 += KT) {
        const int nk = (int) min((int64_t) KT, j1 - t0);
        __syncthreads();
        // the tile's keys and values: 16-byte loads
        for (int i = tid; i < KT * D / 8; i += NT) {
            const int k = i / (D / 8), c = (i % (D / 8)) * 8;
            uint4 kvv = make_uint4(0, 0, 0, 0), vvv = make_uint4(0, 0, 0, 0);
            if (k < nk) {
                kvv = *reinterpret_cast<const uint4*>(kb + (t0 + k) * D + c);
                vvv = *reinterpret_cast<const uint4*>(vb + (t0 + k) * D + c);
            }
            const __half2* kh = reinterpret_cast<const __half2*>(&kvv);
            const __half2* vh = reinterpret_cast<const __half2*>(&vvv);
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                ksh[k][c / 2 + w] = kh[w];
                vsh[k][c / 2 + w] = vh[w];
            }
        }
        __syncthreads();
        // scores: (head, key) pairs, G * KT of them, NT threads
        for (int i = tid; i < G * KT; i += NT) {
            const int h = i / KT, k = i % KT;
            float s = -INFINITY;
            if (k < nk) {
                s = 0.0f;
#pragma unroll 16
                for (int d = 0; d < D / 2; ++d) {
                    const float2 kf = __half22float2(ksh[k][d]);
                    s = __fmaf_rn(qsh[h][2 * d], kf.x, s);
                    s = __fmaf_rn(qsh[h][2 * d + 1], kf.y, s);
                }
            }
            p[h][k] = s;
        }
        __syncthreads();
        // per head (a warp each, G <= 8 warps x 2): the tile's max, the running max, the rescale factor, the probabilities
        for (int h = tid / 32; h < G; h += NT / 32) {
            const int lane = tid % 32;
            const float s = p[h][lane];
            const float tm = warp_max(s);
            const float mo = mrow[h], mn = fmaxf(mo, tm);
            const float e = s == -INFINITY ? 0.0f : expf(s - mn);
            p[h][lane] = e;
            const float ts = warp_sum(e);
            if (lane == 0) {
                const float f = mo == -INFINITY ? 0.0f : expf(mo - mn);
                fac[h] = f;
                lrow[h] = lrow[h] * f + ts;
                mrow[h] = mn;
            }
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < OPT; ++i) {
            const int o = tid + i * NT, h = o / D, d = o % D;
            float a = acc[i] * fac[h];
            const __half* vrow = reinterpret_cast<const __half*>(&vsh[0][0]);
            for (int k = 0; k < nk; ++k) a = __fmaf_rn(p[h][k], __half2float(vrow[k * (D + 2) + d]), a);
            acc[i] = a;
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < OPT; ++i) {
        const int o = tid + i * NT, h = o / D, d = o % D;
        float* pr = part + ((r * Hq + hk * G + h) * splits + sp) * (D + 2);
        pr[d] = acc[i];
        if (d == 0) {
            pr[D] = mrow[h];
            pr[D + 1] = lrow[h];
        }
    }
}

// out [T][Hq][D]: a block (D threads) a (row, query head), its splits merged
__global__ void attn_merge_k(const float* __restrict__ part, int64_t splits, float* __restrict__ out) {
    const int64_t rh = blockIdx.x;
    const float* pr = part + rh * splits * (D + 2);
    float m = -INFINITY;
    for (int64_t s = 0; s < splits; ++s) m = fmaxf(m, pr[s * (D + 2) + D]);
    float l = 0.0f, a = 0.0f;
    for (int64_t s = 0; s < splits; ++s) {
        const float ms = pr[s * (D + 2) + D];
        if (ms == -INFINITY) continue;
        const float f = expf(ms - m);
        l += pr[s * (D + 2) + D + 1] * f;
        a += pr[s * (D + 2) + threadIdx.x] * f;
    }
    out[rh * D + threadIdx.x] = a / l;
}

}  // namespace

extern "C" {

int64_t ns_nhs_attn_splits(ns_gpu* g, int64_t T, int64_t Hkv, int64_t kv) {
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, g->dev) != cudaSuccess || sms <= 0) sms = 32;
    const int64_t blocks = T * Hkv;
    // two blocks an SM at least; a split at least 128 keys
    int64_t s = (2 * sms + blocks - 1) / blocks;
    const int64_t most = (kv + 127) / 128;
    if (s > most) s = most;
    if (s > 64) s = 64;
    return s < 1 ? 1 : s;
}

size_t ns_nhs_attn_scratch(int64_t T, int64_t Hq, int64_t Dh, int64_t splits) {
    return (size_t) T * Hq * splits * (Dh + 2) * sizeof(float);
}

int ns_nhs_attn(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t Dh,
                int64_t cap, int64_t p0, float* out, void* scratch, int64_t splits) {
    if (Dh != D || Hq % Hkv != 0 || Hq / Hkv > GMAX || (Hq / Hkv) * D % NT != 0) return ns_fail("ns_nhs_attn: head 128, 2 to 16 query heads a key head");
    if (p0 + T > cap) return ns_fail("ns_nhs_attn: past the cache's capacity");
    if (splits < 1) return ns_fail("ns_nhs_attn: no splits");
    const int64_t kv = p0 + T;
    const int64_t per = ((kv + splits - 1) / splits + KT - 1) / KT * KT;
    float* part = (float*) scratch;
    const dim3 grid((unsigned) (T * Hkv), (unsigned) splits);
    switch (Hq / Hkv) {
        case 16: attn_part_k<16><<<grid, NT, 0, g->q>>>(q, qs, (const __half*) kc, (const __half*) vc, Hq, Hkv, cap, p0, splits, per, part); break;
        case 8: attn_part_k<8><<<grid, NT, 0, g->q>>>(q, qs, (const __half*) kc, (const __half*) vc, Hq, Hkv, cap, p0, splits, per, part); break;
        case 4: attn_part_k<4><<<grid, NT, 0, g->q>>>(q, qs, (const __half*) kc, (const __half*) vc, Hq, Hkv, cap, p0, splits, per, part); break;
        case 2: attn_part_k<2><<<grid, NT, 0, g->q>>>(q, qs, (const __half*) kc, (const __half*) vc, Hq, Hkv, cap, p0, splits, per, part); break;
        default: return ns_fail("ns_nhs_attn: 2, 4, 8 or 16 query heads a key head");
    }
    NS_LAUNCH_CHECK();
    attn_merge_k<<<(unsigned) (T * Hq), D, 0, g->q>>>(part, splits, out);
    NS_LAUNCH_CHECK();
    return 0;
}

}  // extern "C"
