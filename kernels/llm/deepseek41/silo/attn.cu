// attn.cu: the deepseek41 silo's attention for passes of a few rows (silo.h: ns_ds41s_attend) - a decode step and a
// draft's check. The engine's attend_k (ds41.cu) bit for bit, on 512 threads a (row, head) in place of 128: the scores a
// warp a key (the lanes over D in order, then the warp's tree) with 16 warps in place of 4; the denominator by the first
// 128 threads exactly as attend_k's (the other warps add zeros to its block sum); each output value a thread (attend_k's
// threads made four in turn, each the keys in order). The keys' list made by a warp with ballots, in attend_k's order.
#include "ns.h"
#include "ns_internal.hpp"
#include "silo.h"

#include <cmath>
#include <string>

namespace {

constexpr int NT = 512, NW = NT / 32, MAXK = 2048, OLD = 128;  // threads; the engine's block (its den's partition)

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__global__ void __launch_bounds__(NT) attend1_k(const float* q, const float* ring, int64_t cap, const float* comp, int64_t cs, const int32_t* sel, int64_t K,
                                                const float* sinks, float* out, int64_t H, int64_t D, int64_t pos0, int64_t window, int64_t ratio, float scale) {
    __shared__ float qs[512];
    __shared__ float sc[MAXK];
    __shared__ const float* kp[MAXK];
    __shared__ float red[NW];
    __shared__ int nk;
    const int64_t t = blockIdx.x / H, h = blockIdx.x % H, p = pos0 + t;
    const int id = threadIdx.x, lane = id & 31, wp = id >> 5;
    const float* qr = q + (t * H + h) * D;
    for (int i = id; i < D; i += NT) qs[i] = qr[i];
    // the keys: the window's in position order, then the visible picked rows in sel's order
    const int64_t first = p - window + 1 > 0 ? p - window + 1 : 0;
    const int nwin = (int) (p - first + 1);
    for (int i = id; i < nwin; i += NT) kp[i] = ring + ((first + i) % cap) * D;
    if (wp == 0) {
        int n = nwin;
        if (comp && sel) {
            const int64_t nv = (p + 1) / ratio;
            for (int64_t k0 = 0; k0 < K && n < MAXK; k0 += 32) {
                const int64_t k = k0 + lane;
                const int32_t j = k < K ? sel[t * K + k] : -1;
                const bool ok = j >= 0 && j < nv;
                const unsigned b = __ballot_sync(0xffffffffu, ok);
                const int at = n + __popc(b & ((1u << lane) - 1u));
                if (ok && at < MAXK) kp[at] = comp + (int64_t) j * cs;
                n += __popc(b);
            }
            n = n < MAXK ? n : MAXK;
        }
        if (lane == 0) nk = n;
    }
    __syncthreads();
    const int n = nk;
    for (int k = wp; k < n; k += NW) {
        const float* kr = kp[k];
        float s = 0.f;
        for (int64_t d = lane; d < D; d += 32) s += qs[d] * kr[d];
        s = wsum(s);
        if (lane == 0) sc[k] = s * scale;
    }
    __syncthreads();
    const float sink = sinks[h];
    // the max (any order)
    float m = sink;
    for (int k = id; k < n; k += NT) m = fmaxf(m, sc[k]);
    m = wmax(m);
    if (lane == 0) red[wp] = m;
    __syncthreads();
    m = -INFINITY;
    for (int i = 0; i < NW; ++i) m = fmaxf(m, red[i]);
    __syncthreads();
    // the denominator as attend_k's 128 threads make it: thread id < 128 its keys id, id + 128, ...; then its warps' trees
    // and their sum in warp order
    float den = 0.f;
    if (id < OLD) {
        for (int k = id; k < n; k += OLD) {
            const float e = __expf(sc[k] - m);
            sc[k] = e;
            den += e;
        }
    }
    den = wsum(den);
    if (lane == 0) red[wp] = den;
    __syncthreads();
    float tot = 0.f;
    for (int i = 0; i < OLD / 32; ++i) tot += red[i];
    den = tot + __expf(sink - m);
    const float inv = 1.f / den;
    float* o = out + (t * H + h) * D;
    for (int64_t d = id; d < D; d += NT) {
        float v = 0.f;
        for (int k = 0; k < n; ++k) v += sc[k] * kp[k][d];
        o[d] = v * inv;
    }
}

// attend1_k's variants for NS_DS41_MV_BENCH (ns_ds41s_attend_cfg), the same bits: HG heads a block (each key read once for
// them: the keys' and values' rows are one for all the heads), L the keys' loads as global ones (ld.global.nc, not
// generic: kp's pointers are shared memory's to the compiler), E the exponentials made by all NT threads into sc before
// the 128 threads' denominator sums them (attend1_k: those 128 threads make them as they sum). Every value is
// attend1_k's: its fused multiply-adds in its order, the max (any order), the denominator by 128 threads a head in
// attend_k's partition (heads HG: threads 128 h .. 128 h + 127), the outputs a thread a value, the keys in order.
template <bool L>
__device__ __forceinline__ float ldk(const float* p) {
    if constexpr (L) return __ldg(p);
    else return *p;
}

// ds41.cu rope_k's parameters (R: the output's inverse rope folded in, dims [D - n_dims, D) of each head)
struct RopeQ {
    int64_t n_dims;
    float theta_scale, freq_scale, ext_factor, corr0, corr1, mscale;
};

// rope_k's rotation of pair p at position pos, inverse (sin_sign -1): the value this thread holds (`mine`, even: x0, odd:
// x1) and its pair's (`other`), the same rounded operations
__device__ __forceinline__ float rope_inv(float mine, float other, bool odd, int64_t p, int64_t pos, const RopeQ& r) {
    float theta_extrap = (float) pos;
    for (int64_t k = 0; k < p; ++k) theta_extrap = __fmul_rn(theta_extrap, r.theta_scale);
    const float theta_interp = __fmul_rn(r.freq_scale, theta_extrap);
    float theta = theta_interp, ms = r.mscale;
    if (r.ext_factor != 0.0f) {
        const float y = __fdiv_rn(__fsub_rn((float) p, r.corr0), fmaxf(0.001f, __fsub_rn(r.corr1, r.corr0)));
        const float ramp_mix = __fmul_rn(__fsub_rn(1.f, fminf(1.f, fmaxf(0.f, y))), r.ext_factor);
        theta = __fadd_rn(__fmul_rn(theta_interp, __fsub_rn(1.f, ramp_mix)), __fmul_rn(theta_extrap, ramp_mix));
        ms = __fmul_rn(ms, __fadd_rn(1.0f, __fmul_rn(0.1f, logf(__fdiv_rn(1.0f, r.freq_scale)))));
    }
    const float c = __fmul_rn(cosf(theta), ms), s = __fmul_rn(__fmul_rn(sinf(theta), ms), -1.f);
    const float x0 = odd ? other : mine, x1 = odd ? mine : other;
    return odd ? __fadd_rn(__fmul_rn(x0, s), __fmul_rn(x1, c)) : __fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s));
}

template <int HG, bool L, bool E, bool R = false>
__global__ void __launch_bounds__(NT) attendx_k(const float* q, const float* ring, int64_t cap, const float* comp, int64_t cs, const int32_t* sel, int64_t K,
                                                const float* sinks, float* out, int64_t H, int64_t D, int64_t pos0, int64_t window, int64_t ratio, float scale,
                                                RopeQ rq = {}) {
    constexpr int MK = HG <= 2 ? MAXK : MAXK / 2;
    static_assert(HG * OLD <= NT, "a head's 128 threads each");
    __shared__ float qs[HG][512];
    __shared__ float sc[HG][MK];
    __shared__ const float* kp[MK];
    __shared__ float red[HG][NW];
    __shared__ float mh[HG], inv[HG];
    __shared__ int nk;
    const int64_t ng = H / HG, t = blockIdx.x / ng, h0 = (blockIdx.x % ng) * HG, p = pos0 + t;
    const int id = threadIdx.x, lane = id & 31, wp = id >> 5;
    for (int i = id; i < HG * D; i += NT) qs[i / D][i % D] = q[(t * H + h0) * D + i];
    const int64_t first = p - window + 1 > 0 ? p - window + 1 : 0;
    const int nwin = (int) (p - first + 1);
    for (int i = id; i < nwin; i += NT) kp[i] = ring + ((first + i) % cap) * D;
    if (wp == 0) {
        int n = nwin;
        if (comp && sel) {
            const int64_t nv = (p + 1) / ratio;
            for (int64_t k0 = 0; k0 < K && n < MK; k0 += 32) {
                const int64_t k = k0 + lane;
                const int32_t j = k < K ? sel[t * K + k] : -1;
                const bool ok = j >= 0 && j < nv;
                const unsigned b = __ballot_sync(0xffffffffu, ok);
                const int at = n + __popc(b & ((1u << lane) - 1u));
                if (ok && at < MK) kp[at] = comp + (int64_t) j * cs;
                n += __popc(b);
            }
            n = n < MK ? n : MK;
        }
        if (lane == 0) nk = n;
    }
    __syncthreads();
    const int n = nk;
    for (int k = wp; k < n; k += NW) {
        const float* kr = kp[k];
        float s[HG];
#pragma unroll
        for (int h = 0; h < HG; ++h) s[h] = 0.f;
        for (int64_t d = lane; d < D; d += 32) {
            const float kv = ldk<L>(kr + d);
#pragma unroll
            for (int h = 0; h < HG; ++h) s[h] = fmaf(qs[h][d], kv, s[h]);
        }
#pragma unroll
        for (int h = 0; h < HG; ++h) {
            const float v = wsum(s[h]);
            if (lane == 0) sc[h][k] = v * scale;
        }
    }
    __syncthreads();
    // the max of each head (any order)
#pragma unroll
    for (int h = 0; h < HG; ++h) {
        float m = sinks[h0 + h];
        for (int k = id; k < n; k += NT) m = fmaxf(m, sc[h][k]);
        m = wmax(m);
        if (lane == 0) red[h][wp] = m;
    }
    __syncthreads();
    if (id < HG) {
        float m = -INFINITY;
        for (int i = 0; i < NW; ++i) m = fmaxf(m, red[id][i]);
        mh[id] = m;
    }
    __syncthreads();
    if constexpr (E) {
#pragma unroll
        for (int h = 0; h < HG; ++h) {
            const float m = mh[h];
            for (int k = id; k < n; k += NT) sc[h][k] = __expf(sc[h][k] - m);
        }
        __syncthreads();
    }
    // the denominators: head hh's by threads 128 hh .. 128 hh + 127 as attend_k's 128 threads make it
    const int hh = id / OLD, i2 = id % OLD;
    if (hh < HG) {
        const float m = mh[hh];
        float den = 0.f;
        for (int k = i2; k < n; k += OLD) {
            if constexpr (E) {
                den += sc[hh][k];
            } else {
                const float e = __expf(sc[hh][k] - m);
                sc[hh][k] = e;
                den += e;
            }
        }
        den = wsum(den);
        if (lane == 0) red[hh][i2 >> 5] = den;
    }
    __syncthreads();
    if (id < HG) {
        float tot = 0.f;
        for (int i = 0; i < OLD / 32; ++i) tot += red[id][i];
        inv[id] = 1.f / (tot + __expf(sinks[h0 + id] - mh[id]));
    }
    __syncthreads();
    for (int64_t d = id; d < D; d += NT) {
        float v[HG];
#pragma unroll
        for (int h = 0; h < HG; ++h) v[h] = 0.f;
        for (int k = 0; k < n; ++k) {
            const float kv = ldk<L>(kp[k] + d);
#pragma unroll
            for (int h = 0; h < HG; ++h) v[h] = fmaf(sc[h][k], kv, v[h]);
        }
#pragma unroll
        for (int h = 0; h < HG; ++h) {
            float y = v[h] * inv[h];
            if constexpr (R) {
                // (D == NT: every lane here, pairs in adjacent lanes)
                const float o = __shfl_xor_sync(0xffffffffu, y, 1);
                const int64_t off = D - rq.n_dims;
                if (d >= off) y = rope_inv(y, o, (d - off) & 1, (d - off) >> 1, p, rq);
            }
            out[(t * H + h0 + h) * D + d] = y;
        }
    }
}

template <int HG, bool L, bool E>
int attendx_launch(ns_gpu* g, const float* q, const float* ring, int64_t cap, const float* comp, int64_t cs, const int32_t* sel, int64_t K, const float* sinks,
                   float* out, int64_t T, int64_t H, int64_t D, int64_t pos0, int64_t window, int64_t ratio, float scale) {
    constexpr int MK = HG <= 2 ? MAXK : MAXK / 2;
    if (H % HG || window + K > MK) return ns_fail("ns_ds41s_attend_cfg: a shape this variant does not take");
    attendx_k<HG, L, E><<<(unsigned) (T * H / HG), NT, 0, g->q>>>(q, ring, cap, comp, cs, sel, K, sinks, out, H, D, pos0, window, ratio > 0 ? ratio : 1, scale);
    return 0;
}

}  // namespace

extern "C" {

int ns_ds41s_attend_rope(ns_gpu* g, int hg, const float* q, const float* ring, int64_t cap, const float* comp, int64_t cs, const int32_t* sel, int64_t K,
                         const float* sinks, float* out, int64_t T, int64_t H, int64_t D, int64_t pos0, int64_t window, int64_t ratio, float scale, int64_t n_dims,
                         float theta_scale, float freq_scale, float ext_factor, float corr0, float corr1, float mscale) {
    NS_TRY
    if (!ns_ds41s_attend_supported(T, H, D, window, K) || window > cap || D != NT || (n_dims & 1) || n_dims <= 0 || n_dims > D || (hg != 1 && hg != 2 && hg != 4) || H % hg ||
        (hg == 4 && window + K > MAXK / 2))
        return ns_fail("ns_ds41s_attend_rope: a shape it does not take");
    NS_CU(cudaSetDevice(g->dev));
    const RopeQ r{n_dims, theta_scale, freq_scale, ext_factor, corr0, corr1, mscale};
    const int64_t rt = ratio > 0 ? ratio : 1;
    if (hg == 4)
        attendx_k<4, false, false, true><<<(unsigned) (T * H / 4), NT, 0, g->q>>>(q, ring, cap, comp, cs, sel, K, sinks, out, H, D, pos0, window, rt, scale, r);
    else if (hg == 2)
        attendx_k<2, false, false, true><<<(unsigned) (T * H / 2), NT, 0, g->q>>>(q, ring, cap, comp, cs, sel, K, sinks, out, H, D, pos0, window, rt, scale, r);
    else
        attendx_k<1, false, false, true><<<(unsigned) (T * H), NT, 0, g->q>>>(q, ring, cap, comp, cs, sel, K, sinks, out, H, D, pos0, window, rt, scale, r);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_ds41s_attend_cfg(ns_gpu* g, int cfg, const float* q, const float* ring, int64_t cap, const float* comp, int64_t cs, const int32_t* sel, int64_t K,
                        const float* sinks, float* out, int64_t T, int64_t H, int64_t D, int64_t pos0, int64_t window, int64_t ratio, float scale) {
    if (cfg == 0) return ns_ds41s_attend(g, q, ring, cap, comp, cs, sel, K, sinks, out, T, H, D, pos0, window, ratio, scale);
    NS_TRY
    if (!ns_ds41s_attend_supported(T, H, D, window, K) || window > cap) return ns_fail("ns_ds41s_attend_cfg: a shape it does not take");
    NS_CU(cudaSetDevice(g->dev));
    int r;
    switch (cfg) {
#define AX(hg, l, e) \
    case (hg) | (e) << 4 | (l) << 8: r = attendx_launch<hg, l, e>(g, q, ring, cap, comp, cs, sel, K, sinks, out, T, H, D, pos0, window, ratio, scale); break;
        AX(1, 0, 0) AX(1, 1, 0) AX(1, 0, 1) AX(1, 1, 1)
        AX(2, 0, 0) AX(2, 1, 0) AX(2, 0, 1) AX(2, 1, 1)
        AX(4, 0, 0) AX(4, 1, 0) AX(4, 1, 1)
#undef AX
        default: return ns_fail("ns_ds41s_attend_cfg: no such variant");
    }
    if (r) return r;
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_ds41s_attend_supported(int64_t T, int64_t H, int64_t D, int64_t window, int64_t K) {
    return T >= 1 && T < 16 && H > 0 && D > 0 && D <= 512 && window + K <= MAXK;
}

int ns_ds41s_attend(ns_gpu* g, const float* q, const float* ring, int64_t cap, const float* comp, int64_t cs, const int32_t* sel, int64_t K, const float* sinks,
                    float* out, int64_t T, int64_t H, int64_t D, int64_t pos0, int64_t window, int64_t ratio, float scale) {
    NS_TRY
    if (!ns_ds41s_attend_supported(T, H, D, window, K) || window > cap) return ns_fail("ns_ds41s_attend: a shape it does not take");
    NS_CU(cudaSetDevice(g->dev));
    attend1_k<<<(unsigned) (T * H), NT, 0, g->q>>>(q, ring, cap, comp, cs, sel, K, sinks, out, H, D, pos0, window, ratio > 0 ? ratio : 1, scale);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

}  // extern "C"
