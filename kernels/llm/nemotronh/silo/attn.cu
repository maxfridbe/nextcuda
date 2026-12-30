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

// Decode (one row): a block (128 threads, 4 warps) a (key head, split). Keys loaded in coalesced 16-byte tiles of
// KT_DEC=32 into shared memory (bank-conflict-free stride D/2+1); each warp handles G/4 query heads across all 32 keys
// (one key per lane), computing scores and online softmax purely in registers with hardware __expf; then all 128 threads
// read values coalesced across D and accumulate all G heads.
constexpr int DK = 256, KT_DEC = 32, DT = 128;

__global__ void __launch_bounds__(256) kv_store_dec_pos_k(const float* __restrict__ k, const float* __restrict__ v, __half* __restrict__ kc,
                                                          __half* __restrict__ vc, int64_t Hkv, int64_t cap, const int64_t* __restrict__ p0_dev) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= Hkv * D) return;
    const int64_t hk = idx / D;
    const int d = idx % D;
    const int64_t p0 = *p0_dev;
    if (p0 < 0 || p0 >= cap) return;
    kc[(hk * cap + p0) * D + d] = __float2half_rn(k[idx]);
    vc[(hk * cap + p0) * D + d] = __float2half_rn(v[idx]);
}

template <int G, bool DEV_POS>
__global__ void __launch_bounds__(DT, 4) attn_dec_k(const float* __restrict__ q, int64_t qs, const __half* __restrict__ kc, const __half* __restrict__ vc,
                                                    int64_t Hq, int64_t Hkv, int64_t cap, int64_t p0_val, const int64_t* __restrict__ p0_dev, int64_t splits,
                                                    int64_t per_val, float* __restrict__ part) {
    __shared__ __align__(16) float qsh[G][D];
    __shared__ __align__(16) __half2 ksh[KT_DEC][D / 2 + 1];
    __shared__ __align__(16) float sc[G][KT_DEC];
    __shared__ float fac[G], lsum[G], mrun[G];
    const int64_t hk = blockIdx.x, sp = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t p0 = DEV_POS ? *p0_dev : p0_val;
    const int64_t kv = p0 + 1;
    const int64_t per = DEV_POS ? ((kv + splits - 1) / splits + KT - 1) / KT * KT : per_val;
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
    constexpr int HPW = G >= 4 ? G / 4 : 1;
    for (int64_t c0 = j0; c0 < j1; c0 += KT_DEC) {
        const int nk = (int) min((int64_t) KT_DEC, j1 - c0);
        __syncthreads();
        // Coalesced 16-byte global loads: 32 keys x 16 uint4s = 512 uint4s / 128 threads = 4 uint4s/thread
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = tid + u * DT;
            const int kk = i >> 4, c8 = (i & 15) * 4;
            uint4 kvv = make_uint4(0, 0, 0, 0);
            if (kk < nk) kvv = *reinterpret_cast<const uint4*>(kb + (c0 + kk) * D + c8 * 2);
            const __half2* kh = reinterpret_cast<const __half2*>(&kvv);
#pragma unroll
            for (int w = 0; w < 4; ++w) ksh[kk][c8 + w] = kh[w];
        }
        __syncthreads();
        // Each warp scores its HPW query heads across all 32 keys (lane = key index; stride 65 -> zero bank conflicts; qsh broadcast)
        if (G >= 4 || warp < G) {
            const int h0 = warp * HPW;
            float s[HPW];
#pragma unroll
            for (int hi = 0; hi < HPW; ++hi) s[hi] = 0.0f;
            if (lane < nk) {
#pragma unroll 8
                for (int d = 0; d < D / 2; ++d) {
                    const float2 kf = __half22float2(ksh[lane][d]);
#pragma unroll
                    for (int hi = 0; hi < HPW; ++hi) {
                        const float2 qf = *reinterpret_cast<const float2*>(&qsh[h0 + hi][2 * d]);
                        s[hi] = __fmaf_rn(qf.x, kf.x, s[hi]);
                        s[hi] = __fmaf_rn(qf.y, kf.y, s[hi]);
                    }
                }
            }
#pragma unroll
            for (int hi = 0; hi < HPW; ++hi) {
                const int h = h0 + hi;
                const float sv = lane < nk ? s[hi] : -INFINITY;
                const float tm = warp_max(sv);
                const float mo = mrun[h], mn = fmaxf(mo, tm);
                const float e = lane < nk ? __expf(sv - mn) : 0.0f;
                sc[h][lane] = e;
                const float ts = warp_sum(e);
                if (lane == 0) {
                    const float f = mo == -INFINITY ? 0.0f : __expf(mo - mn);
                    fac[h] = f;
                    lsum[h] = lsum[h] * f + ts;
                    mrun[h] = mn;
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < G; ++h) acc[h] *= fac[h];
        // Coalesced value reads: thread tid = dim 0..127 across all G heads, 4 keys at a time
        const int nk4 = (nk + 3) & ~3;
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

// Prompt passes (T >= 8, G == 16): FP16 tensor-core FlashAttention (mma.sync m16n8k16, f32 sums).
// A block = TCW=8 query rows x 1 key head; each warp owns 1 row x all 16 query heads (M=16).
// 32-key tiles in shared memory (17.4 KiB) keep register pressure <=128/thread (zero spills, 2 blocks/SM).
constexpr int TCW = 8, TCT = 32, TCP = D + 8;

__device__ __forceinline__ float ex2_approx(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ uint32_t tc_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(fminf(fmaxf(a, -65504.f), 65504.f), fminf(fmaxf(b, -65504.f), 65504.f));
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ void tc_mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void tc_ldsm(uint32_t* b, const __half* p) {
    const uint32_t at = (uint32_t) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(at));
}
__device__ __forceinline__ void tc_ldsm_t(uint32_t* b, const __half* p) {
    const uint32_t at = (uint32_t) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(at));
}

__global__ void __launch_bounds__(TCW * 32) attn_tc_prompt_k(const float* __restrict__ q, int64_t qs, const __half* __restrict__ kc,
                                                             const __half* __restrict__ vc, int64_t T, int64_t Hq, int64_t cap, int64_t p0,
                                                             float* __restrict__ out) {
    __shared__ __align__(16) __half ks[TCT][TCP];
    __shared__ __align__(16) __half vs[TCT][TCP];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, tig = lane & 3;
    const int64_t kvh = blockIdx.y;
    const int64_t r0 = (int64_t) blockIdx.x * TCW;
    const int64_t t = min(r0 + warp, T - 1);
    const bool mine = r0 + warp < T;
    const int64_t rp = p0 + t;
    const int64_t bhi = p0 + min(r0 + TCW, T);
    uint32_t qa[8][4];
    {
        const float* qr = q + t * qs + (kvh * 16 + g) * D + tig * 2;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float2 x0 = *reinterpret_cast<const float2*>(qr + c * 16);
            const float2 x1 = *reinterpret_cast<const float2*>(qr + 8 * D + c * 16);
            const float2 x2 = *reinterpret_cast<const float2*>(qr + c * 16 + 8);
            const float2 x3 = *reinterpret_cast<const float2*>(qr + 8 * D + c * 16 + 8);
            qa[c][0] = tc_h2(x0.x, x0.y);
            qa[c][1] = tc_h2(x1.x, x1.y);
            qa[c][2] = tc_h2(x2.x, x2.y);
            qa[c][3] = tc_h2(x3.x, x3.y);
        }
    }
    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float mx[2] = {-1e30f, -1e30f}, sum[2] = {0.0f, 0.0f};
    const float sl2 = rsqrtf((float) D) * 1.4426950408889634f;
    const __half* kb = kc + kvh * cap * D;
    const __half* vb = vc + kvh * cap * D;
    for (int64_t k0 = 0; k0 < bhi; k0 += TCT) {
        __syncthreads();
        for (int i = threadIdx.x; i < TCT * (D / 8); i += TCW * 32) {
            const int kk = i >> 4, c = (i & 15) * 8;
            const int64_t kp = k0 + kk;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (kp < bhi) {
                kv = *reinterpret_cast<const uint4*>(kb + kp * D + c);
                vv = *reinterpret_cast<const uint4*>(vb + kp * D + c);
            }
            *reinterpret_cast<uint4*>(&ks[kk][c]) = kv;
            *reinterpret_cast<uint4*>(&vs[kk][c]) = vv;
        }
        __syncthreads();
        if (!mine || k0 > rp) continue;
        float sc[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) sc[i][0] = sc[i][1] = sc[i][2] = sc[i][3] = 0.0f;
#pragma unroll
        for (int up = 0; up < 2; ++up) {
            const __half* kr = ks[16 * up + (lane >> 4) * 8 + (lane & 7)];
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                uint32_t bb[4];
                tc_ldsm(bb, kr + c * 16 + (lane & 8));
                tc_mma(sc[2 * up], qa[c], bb[0], bb[1]);
                tc_mma(sc[2 * up + 1], qa[c], bb[2], bb[3]);
            }
        }
        uint32_t pa_[2][4];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float best = mx[h];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t kp = k0 + (i >> 1) * 8 + tig * 2 + (i & 1);
                float& v = sc[i >> 1][2 * h + (i & 1)];
                v = kp <= rp ? v * sl2 : -1e30f;
                best = fmaxf(best, v);
            }
            best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, 1));
            best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, 2));
            const float fade = ex2_approx(mx[h] - best);
            mx[h] = best;
            sum[h] *= fade;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                o[i][2 * h] *= fade;
                o[i][2 * h + 1] *= fade;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float x = ex2_approx(sc[i][2 * h] - best), y = ex2_approx(sc[i][2 * h + 1] - best);
                sum[h] += x + y;
                pa_[i >> 1][(i & 1) * 2 + h] = tc_h2(x, y);
            }
        }
#pragma unroll
        for (int up = 0; up < 2; ++up) {
            const __half* vr = vs[16 * up + (lane & 15)];
#pragma unroll
            for (int part = 0; part < 8; ++part) {
                uint32_t bb[4];
                tc_ldsm_t(bb, vr + part * 16 + (lane >> 4) * 8);
                tc_mma(o[2 * part], pa_[up], bb[0], bb[1]);
                tc_mma(o[2 * part + 1], pa_[up], bb[2], bb[3]);
            }
        }
    }
    if (!mine) return;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        float all = sum[h] + __shfl_xor_sync(0xffffffffu, sum[h], 1);
        all += __shfl_xor_sync(0xffffffffu, all, 2);
        const float inv = all > 0.0f ? 1.0f / all : 0.0f;
        const int64_t hd = kvh * 16 + g + 8 * h;
        float* orow = out + (t * Hq + hd) * D + tig * 2;
#pragma unroll
        for (int i = 0; i < 16; ++i) *reinterpret_cast<float2*>(orow + i * 8) = make_float2(o[i][2 * h] * inv, o[i][2 * h + 1] * inv);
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
        const float f = ms == -INFINITY ? 0.0f : __expf(ms - m);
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
// NS_NHS_ATTN_TC=0: prompt rows by float32 attn_part_k instead of FP16 tensor cores
static bool tc_on() {
    static const bool on = [] { const char* v = std::getenv("NS_NHS_ATTN_TC"); return !(v && v[0] == '0'); }();
    return on;
}
static int dev_sms(int dev) {
    static int cache[64] = {};
    const int di = dev & 63;
    int s = cache[di];
    if (!s) {
        if (cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || s <= 0) s = 32;
        cache[di] = s;
    }
    return s;
}

extern "C" {

int64_t ns_nhs_attn_splits(ns_gpu* g, int64_t T, int64_t Hkv, int64_t kv) {
    const int sms = dev_sms(g->dev);
    const int64_t blocks = T * Hkv;
    if (T >= 8 && tc_on()) return 1;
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
    NS_CU(cudaSetDevice(g->dev));
    if (Dh != D || Hq % Hkv != 0 || Hq / Hkv > GMAX || (Hq / Hkv) * D % NT != 0) return ns_fail("ns_nhs_attn: head 128, 2 to 16 query heads a key head");
    if (p0 + T > cap) return ns_fail("ns_nhs_attn: past the cache's capacity");
    if (splits < 1) return ns_fail("ns_nhs_attn: no splits");
    const int64_t kv = p0 + T;
    const int64_t per = ((kv + splits - 1) / splits + KT - 1) / KT * KT;
    float* part = (float*) scratch;
    const dim3 grid((unsigned) (T * Hkv), (unsigned) splits);
    if (T == 1 && dec_on()) {
        switch (Hq / Hkv) {
            case 16: attn_dec_k<16, false><<<grid, DT, 0, g->q>>>(q, qs, (const __half*) kc, (const __half*) vc, Hq, Hkv, cap, p0, nullptr, splits, per, part); break;
            case 8: attn_dec_k<8, false><<<grid, DT, 0, g->q>>>(q, qs, (const __half*) kc, (const __half*) vc, Hq, Hkv, cap, p0, nullptr, splits, per, part); break;
            case 4: attn_dec_k<4, false><<<grid, DT, 0, g->q>>>(q, qs, (const __half*) kc, (const __half*) vc, Hq, Hkv, cap, p0, nullptr, splits, per, part); break;
            case 2: attn_dec_k<2, false><<<grid, DT, 0, g->q>>>(q, qs, (const __half*) kc, (const __half*) vc, Hq, Hkv, cap, p0, nullptr, splits, per, part); break;
            default: return ns_fail("ns_nhs_attn: 2, 4, 8 or 16 query heads a key head");
        }
        NS_LAUNCH_CHECK();
        attn_merge_k<<<(unsigned) Hq, D, 0, g->q>>>(part, splits, out);
        NS_LAUNCH_CHECK();
        return 0;
    }
    if (T >= 8 && Hq == 16 * Hkv && tc_on()) {
        const dim3 tgrid((unsigned) ((T + TCW - 1) / TCW), (unsigned) Hkv);
        attn_tc_prompt_k<<<tgrid, TCW * 32, 0, g->q>>>(q, qs, (const __half*) kc, (const __half*) vc, T, Hq, cap, p0, out);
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

int ns_nhs_attn_dec_pos(ns_gpu* g, const float* q, const float* k, const float* v, void* kc, void* vc, int64_t Hq, int64_t Hkv, int64_t Dh,
                        int64_t cap, const int64_t* p0_dev, float* out, void* scratch, int64_t splits) {
    NS_CU(cudaSetDevice(g->dev));
    if (Dh != D || Hq % Hkv != 0 || Hq / Hkv > GMAX || (Hq / Hkv) * D % NT != 0) return ns_fail("ns_nhs_attn_dec_pos: head 128, 2 to 16 query heads a key head");
    if (splits < 1) return ns_fail("ns_nhs_attn_dec_pos: no splits");
    const unsigned kv_blk = (unsigned) ((Hkv * D + 255) / 256);
    kv_store_dec_pos_k<<<kv_blk, 256, 0, g->q>>>(k, v, (__half*) kc, (__half*) vc, Hkv, cap, p0_dev);
    NS_LAUNCH_CHECK();
    float* part = (float*) scratch;
    const dim3 grid((unsigned) Hkv, (unsigned) splits);
    switch (Hq / Hkv) {
        case 16: attn_dec_k<16, true><<<grid, DT, 0, g->q>>>(q, Hq * D, (const __half*) kc, (const __half*) vc, Hq, Hkv, cap, 0, p0_dev, splits, 0, part); break;
        case 8: attn_dec_k<8, true><<<grid, DT, 0, g->q>>>(q, Hq * D, (const __half*) kc, (const __half*) vc, Hq, Hkv, cap, 0, p0_dev, splits, 0, part); break;
        case 4: attn_dec_k<4, true><<<grid, DT, 0, g->q>>>(q, Hq * D, (const __half*) kc, (const __half*) vc, Hq, Hkv, cap, 0, p0_dev, splits, 0, part); break;
        case 2: attn_dec_k<2, true><<<grid, DT, 0, g->q>>>(q, Hq * D, (const __half*) kc, (const __half*) vc, Hq, Hkv, cap, 0, p0_dev, splits, 0, part); break;
        default: return ns_fail("ns_nhs_attn_dec_pos: 2, 4, 8 or 16 query heads a key head");
    }
    NS_LAUNCH_CHECK();
    attn_merge_k<<<(unsigned) Hq, D, 0, g->q>>>(part, splits, out);
    NS_LAUNCH_CHECK();
    return 0;
}

}  // extern "C"
