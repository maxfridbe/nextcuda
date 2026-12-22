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
#include <cstdlib>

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

// Decode (one row): a block (128 threads) a (key head, split). Its keys in chunks of DK: a thread a key scores it against
// the G query heads (the key's row read once, 16 bytes at a time; the queries broadcast from shared memory), a warp a head
// takes the chunk's softmax (running max and sum), then a thread a dim sums the chunk's values for all G heads (the value
// row read once, coalesced). The same partial results as attn_part_k (merged by attn_merge_k).
constexpr int DK = 256, DT = 128, SCS = DK + 4;
template <int G>
__global__ void __launch_bounds__(DT) attn_dec_k(const float* __restrict__ q, int64_t qs, const __half* __restrict__ kc, const __half* __restrict__ vc,
                                                 int64_t Hq, int64_t Hkv, int64_t cap, int64_t p0, int64_t splits, int64_t per, float* __restrict__ part) {
    __shared__ __align__(16) float qsh[G][D];
    __shared__ __align__(16) float sc[G][SCS];
    __shared__ float fac[G], lsum[G], mrun[G];
    const int64_t hk = blockIdx.x, sp = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t kv = p0 + 1;
    const int64_t j0 = sp * per, j1 = min(kv, j0 + per);
    const float scale = rsqrtf((float) D);
    for (int i = tid; i < G * D; i += DT) qsh[i / D][i % D] = q[(hk * G + i / D) * D + i % D] * scale;
    if (tid < G) {
        mrun[tid] = -INFINITY;
        lsum[tid] = 0.0f;
    }
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    const __half* kb = kc + hk * cap * D;
    const __half* vb = vc + hk * cap * D;
    for (int64_t c0 = j0; c0 < j1; c0 += DK) {
        const int nk = (int) min((int64_t) DK, j1 - c0);
        __syncthreads();
        // scores: two keys a thread, the queries read four at a time (each read used for both keys)
        for (int kk = 2 * tid; kk < nk; kk += 2 * DT) {
            const bool two = kk + 1 < nk;
            const uint4* ka = reinterpret_cast<const uint4*>(kb + (c0 + kk) * D);
            const uint4* kb2 = reinterpret_cast<const uint4*>(kb + (c0 + kk + (two ? 1 : 0)) * D);
            float s0[G], s1[G];
#pragma unroll
            for (int h = 0; h < G; ++h) s0[h] = s1[h] = 0.0f;
#pragma unroll 2
            for (int c = 0; c < D / 8; ++c) {
                const uint4 ua = ka[c], ub = kb2[c];
                const __half2* ha = reinterpret_cast<const __half2*>(&ua);
                const __half2* hb = reinterpret_cast<const __half2*>(&ub);
                float fa[8], fb[8];
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const float2 x = __half22float2(ha[w]), y = __half22float2(hb[w]);
                    fa[2 * w] = x.x;
                    fa[2 * w + 1] = x.y;
                    fb[2 * w] = y.x;
                    fb[2 * w + 1] = y.y;
                }
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 q0 = *reinterpret_cast<const float4*>(&qsh[h][c * 8]);
                    const float4 q1 = *reinterpret_cast<const float4*>(&qsh[h][c * 8 + 4]);
                    const float qv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        s0[h] = __fmaf_rn(qv[i], fa[i], s0[h]);
                        s1[h] = __fmaf_rn(qv[i], fb[i], s1[h]);
                    }
                }
            }
#pragma unroll
            for (int h = 0; h < G; ++h) {
                sc[h][kk] = s0[h];
                if (two) sc[h][kk + 1] = s1[h];
            }
        }
        __syncthreads();
        const int nk4 = (nk + 3) & ~3;
        for (int h = warp; h < G; h += DT / 32) {
            float m = -INFINITY;
            for (int kk = lane; kk < nk; kk += 32) m = fmaxf(m, sc[h][kk]);
            m = warp_max(m);
            const float mo = mrun[h], mn = fmaxf(mo, m);
            float sum = 0.0f;
            for (int kk = lane; kk < nk4; kk += 32) {
                const float e = kk < nk ? expf(sc[h][kk] - mn) : 0.0f;
                sc[h][kk] = e;
                sum += e;
            }
            sum = warp_sum(sum);
            if (lane == 0) {
                const float f = mo == -INFINITY ? 0.0f : expf(mo - mn);
                fac[h] = f;
                lsum[h] = lsum[h] * f + sum;
                mrun[h] = mn;
            }
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < G; ++h) acc[h] *= fac[h];
        // values: a thread a dim for all G heads, four keys at a time (the probabilities read four at a time)
        for (int kk = 0; kk < nk4; kk += 4) {
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = kk + i < nk ? __half2float(vb[(c0 + kk + i) * D + tid]) : 0.0f;
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 p = *reinterpret_cast<const float4*>(&sc[h][kk]);
                acc[h] = __fmaf_rn(p.x, v[0], acc[h]);
                acc[h] = __fmaf_rn(p.y, v[1], acc[h]);
                acc[h] = __fmaf_rn(p.z, v[2], acc[h]);
                acc[h] = __fmaf_rn(p.w, v[3], acc[h]);
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < G; ++h) {
        float* pr = part + ((hk * G + h) * splits + sp) * (D + 2);
        pr[tid] = acc[h];
        if (tid == 0) {
            pr[D] = mrun[h];
            pr[D + 1] = lsum[h];
        }
    }
}

// out [T][Hq][D]: a block (D threads) a (row, query head), its splits merged - the splits' weights exp(m_s - m) found
// once (the threads over the splits), then a thread a dim sums the splits' outputs (independent loads)
constexpr int MS = 1024;
__global__ void attn_merge_k(const float* __restrict__ part, int64_t splits, float* __restrict__ out) {
    __shared__ float wsh[MS];
    __shared__ float red[D / 32];
    const int64_t rh = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float* pr = part + rh * splits * (D + 2);
    const int ns = (int) (splits < MS ? splits : MS);
    float m = -INFINITY;
    for (int s = tid; s < ns; s += D) m = fmaxf(m, pr[(int64_t) s * (D + 2) + D]);
    m = warp_max(m);
    if (lane == 0) red[warp] = m;
    __syncthreads();
    m = red[0];
#pragma unroll
    for (int w = 1; w < D / 32; ++w) m = fmaxf(m, red[w]);
    __syncthreads();
    float l = 0.0f;
    for (int s = tid; s < ns; s += D) {
        const float ms = pr[(int64_t) s * (D + 2) + D];
        const float f = ms == -INFINITY ? 0.0f : expf(ms - m);
        wsh[s] = f;
        l += pr[(int64_t) s * (D + 2) + D + 1] * f;
    }
    l = warp_sum(l);
    if (lane == 0) red[warp] = l;
    __syncthreads();
    l = 0.0f;
#pragma unroll
    for (int w = 0; w < D / 32; ++w) l += red[w];
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int s = 0;
    for (; s + 4 <= ns; s += 4) {
        a0 = __fmaf_rn(wsh[s], pr[(int64_t) s * (D + 2) + tid], a0);
        a1 = __fmaf_rn(wsh[s + 1], pr[(int64_t) (s + 1) * (D + 2) + tid], a1);
        a2 = __fmaf_rn(wsh[s + 2], pr[(int64_t) (s + 2) * (D + 2) + tid], a2);
        a3 = __fmaf_rn(wsh[s + 3], pr[(int64_t) (s + 3) * (D + 2) + tid], a3);
    }
    for (; s < ns; ++s) a0 = __fmaf_rn(wsh[s], pr[(int64_t) s * (D + 2) + tid], a0);
    out[rh * D + tid] = ((a0 + a1) + (a2 + a3)) / l;
}

}  // namespace

// NS_NHS_ATTN_DEC=0: decode rows by attn_part_k as prompts
static bool dec_on() {
    static const bool on = [] { const char* v = std::getenv("NS_NHS_ATTN_DEC"); return !(v && v[0] == '0'); }();
    return on;
}

extern "C" {

int64_t ns_nhs_attn_splits(ns_gpu* g, int64_t T, int64_t Hkv, int64_t kv) {
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, g->dev) != cudaSuccess || sms <= 0) sms = 32;
    const int64_t blocks = T * Hkv;
    if (T == 1 && dec_on()) {
        // decode (attn_dec_k): splits of DK keys or fewer, at least four blocks an SM while there are keys for them
        int64_t s = (kv + DK - 1) / DK;
        const int64_t want = (4 * sms + blocks - 1) / blocks, most = (kv + KT - 1) / KT;
        const int64_t w = want < most ? want : most;
        if (s < w) s = w;
        if (s > 1024) s = 1024;   // (attn_merge_k's MS)
        return s < 1 ? 1 : s;
    }
    // a split at least a tile of keys (at 128 a decode row of a few hundred keys ran as six
    // blocks of four tiles each: 49 us on the 3060)
    // eight blocks an SM (a decode row is two blocks of key heads: at two an SM, 22K keys were 25 tiles a block in turn and
    // the attention a quarter of the token)
    int64_t s = (8 * sms + blocks - 1) / blocks;
    const int64_t most = (kv + KT - 1) / KT;
    if (s > most) s = most;
    if (s > 256) s = 256;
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
    if (T == 1 && dec_on()) {
        switch (Hq / Hkv) {
            case 16: attn_dec_k<16><<<grid, DT, 0, g->q>>>(q, qs, (const __half*) kc, (const __half*) vc, Hq, Hkv, cap, p0, splits, per, part); break;
            case 8: attn_dec_k<8><<<grid, DT, 0, g->q>>>(q, qs, (const __half*) kc, (const __half*) vc, Hq, Hkv, cap, p0, splits, per, part); break;
            case 4: attn_dec_k<4><<<grid, DT, 0, g->q>>>(q, qs, (const __half*) kc, (const __half*) vc, Hq, Hkv, cap, p0, splits, per, part); break;
            case 2: attn_dec_k<2><<<grid, DT, 0, g->q>>>(q, qs, (const __half*) kc, (const __half*) vc, Hq, Hkv, cap, p0, splits, per, part); break;
            default: return ns_fail("ns_nhs_attn: 2, 4, 8 or 16 query heads a key head");
        }
        NS_LAUNCH_CHECK();
        attn_merge_k<<<(unsigned) Hq, D, 0, g->q>>>(part, splits, out);
        NS_LAUNCH_CHECK();
        return 0;
    }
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
