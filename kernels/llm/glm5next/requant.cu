// requant.cu: GLM-5.3-Flash's dense matrices from the file's Q8_0 to Q4_K or Q5_K on the GPU, only when asked for
// (NS_GLM_DENSE). A copy of the Ergo engine's kernel (kernels/llm/ergo/ergo_requant.cu; engines share no code of their own):
// each column's error weighted by how large its activations are, where an imatrix says so. A thread a group of 32 values, 8
// neighbouring lanes a block of 256. Scale and minimum by least squares from a range of starting steps; then, with the
// block's two scales rounded to halves, the groups' 6-bit codes tried around their rounded values and the halves fitted again
// to what was chosen.
// neighbouring lanes a block of 256. nextcuda's own search: scale and minimum by least squares from a range of starting
// steps; then, with the block's two scales rounded to halves, the groups' 6-bit codes tried around their rounded values and the
// halves fitted again to what was chosen.
#include "ns.h"
#include "ns_internal.hpp"
#include "glm.h"
#include "nh_blocks.cuh"

#include <cuda_fp16.h>
#include <string>

namespace {

__device__ __forceinline__ float sum8(float v) {
    for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float max8(float v) {
    for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// the levels 0 .. N nearest to x = s l + m
template<int N> __device__ __forceinline__ float level(float x, float is, float m) { return fminf(fmaxf(rintf((x - m) * is), 0.f), (float) N); }

// s and m <= 0 that fit the sums of weighted levels and values best
struct Sums { float w, x, l, l2, xl; };
__device__ __forceinline__ bool fit(const Sums& a, float& s, float& m) {
    const float det = a.w * a.l2 - a.l * a.l;
    if (det > 0.f) {
        s = (a.w * a.xl - a.x * a.l) / det;
        m = (a.l2 * a.x - a.l * a.xl) / det;
        if (m > 0.f) m = 0.f, s = a.xl / a.l2;
        return s > 0.f;
    }
    return false;
}

constexpr int TB = 128;

// BITS 4: Q4_K (half d, half dmin, 12 bytes of 6-bit scales and mins, 128 of nibbles); 5: Q5_K (32 bytes of fifth bits before them)
template<int BITS, int SRC>
__global__ void __launch_bounds__(TB) requant_k(const uint8_t* __restrict__ src, const float* __restrict__ imat, int64_t ngroups, int gcols, uint8_t* __restrict__ dst) {
    constexpr int N = (1 << BITS) - 1, BYTES = BITS == 4 ? 144 : 176;
    __shared__ float xs[TB][32], ws[TB][32];
    const int me = threadIdx.x, g = me & 7;
    const int64_t i = (int64_t) blockIdx.x * TB + me;
    if (blockIdx.x * (int64_t) TB >= ngroups) return;
    const bool on = i < ngroups;                       // (a block of threads ends on whole blocks of 256: see the launch)
    float* x = xs[me];
    float* w = ws[me];
    Sums t{0.f, 0.f, 0.f, 0.f, 0.f};
    float lo = 0.f, hi = 0.f;
    if (on) {
        constexpr int spb = nsq::Fmt<SRC>::qk / 32;
        nsq::Sub p;
        nsq::sub<SRC>(src + (i / spb) * nsq::Fmt<SRC>::bytes, (int) (i % spb), p);
        const float* im = imat ? imat + (i % gcols) * 32 : nullptr;
        for (int j = 0; j < 32; ++j) {
            x[j] = (j < 16 ? p.s0 : p.s1) * (float) (int8_t) (p.v[j / 4] >> (8 * (j & 3)));
            w[j] = im ? im[j] : 1.f;
            lo = fminf(lo, x[j]);
            hi = fmaxf(hi, x[j]);
            t.w += w[j];
            t.x += w[j] * x[j];
        }
    } else
        for (int j = 0; j < 32; ++j) x[j] = w[j] = 0.f;
    // the group alone: the best of the starting steps, each fitted, its levels chosen again, and fitted again
    float s = 0.f, m = lo, best = INFINITY;
    if (hi > lo)
        for (int k = 0; k <= 40; ++k) {
            // the range spread over fewer levels than there are (values past both ends clipped) up to slightly more
            float s1 = (hi - lo) / ((float) N * (0.96f + 0.0125f * (float) k)), m1 = lo + 0.5f * ((hi - lo) - s1 * (float) N) * (k > 4 ? 1.f : 0.f);
            m1 = fminf(m1, 0.f);
            for (int r = 0; r < 4; ++r) {
                Sums a{t.w, t.x, 0.f, 0.f, 0.f};
                float e = 0.f;
                const float is = 1.f / s1;
                for (int j = 0; j < 32; ++j) {
                    const float l = level<N>(x[j], is, m1), d = s1 * l + m1 - x[j];
                    e += w[j] * d * d;
                    a.l += w[j] * l;
                    a.l2 += w[j] * l * l;
                    a.xl += w[j] * l * x[j];
                }
                if (e < best) best = e, s = s1, m = m1;
                if (!fit(a, s1, m1)) break;
            }
        }
    // the block: two halves, a 6-bit code of each a group
    float d = max8(s) / 63.f, dm = max8(-m) / 63.f;
    int cs = 0, cm = 0;
    float errb = INFINITY;                             // the block's error with the halves and codes kept
    float kd = 0.f, kdm = 0.f;
    int ks = 0, km = 0;
    for (int r = 0; r < 6; ++r) {
        d = __half2float(__float2half_rn(d));
        dm = __half2float(__float2half_rn(dm));
        const int s0 = d > 0.f ? (int) rintf(s / d) : 0, m0 = dm > 0.f ? (int) rintf(-m / dm) : 0;
        float be = INFINITY;
        Sums a{};
        float bmm = 0.f, bml = 0.f, bxm = 0.f;
        for (int u = -2; u <= 2; ++u)
            for (int v = -2; v <= 2; ++v) {
                const int c = s0 + u, q = m0 + v;
                if (c < 0 || c > 63 || q < 0 || q > 63) continue;
                const float sc = d * (float) c, mn = -dm * (float) q, is = sc > 0.f ? 1.f / sc : 0.f;
                float e = 0.f, l1 = 0.f, l2 = 0.f, xl = 0.f;
                for (int j = 0; j < 32; ++j) {
                    const float l = level<N>(x[j], is, mn), f = sc * l + mn - x[j];
                    e += w[j] * f * f;
                    l1 += w[j] * l;
                    l2 += w[j] * l * l;
                    xl += w[j] * l * x[j];
                }
                if (e < be) {
                    be = e, cs = c, cm = q;
                    // what the fit of d and dm needs: value = d (c l) - dm q
                    a.l2 = (float) (c * c) * l2;
                    a.xl = (float) c * xl;
                    bmm = (float) (q * q) * t.w;
                    bml = (float) (c * q) * l1;
                    bxm = (float) q * t.x;
                }
            }
        const float e = sum8(be);
        if (e < errb) errb = e, kd = d, kdm = dm, ks = cs, km = cm;
        // both halves fitted to the levels and codes just chosen
        const float ll = sum8(a.l2), mm = sum8(bmm), ml = sum8(bml), xl = sum8(a.xl), xm = sum8(bxm), det = ll * mm - ml * ml;
        float nd = d, ndm = dm;
        if (det > 1e-6f * ll * mm) nd = (xl * mm - ml * xm) / det, ndm = (ml * xl - ll * xm) / det;
        else if (ll > 0.f) nd = xl / ll;
        if (!(nd > 0.f)) nd = d;
        if (!(ndm >= 0.f)) ndm = dm;
        // (the group's own best stays the aim of the codes; the halves moved)
        d = nd;
        dm = ndm;
    }
    if (!on) return;
    // the levels, and the block written by its 8 lanes: the even groups' low nibbles with the odd ones' high nibbles
    const float sc = kd * (float) ks, mn = -kdm * (float) km, is = sc > 0.f ? 1.f / sc : 0.f;
    uint8_t* b = dst + (i / 8) * BYTES;
    __syncthreads();
    for (int j = 0; j < 32; ++j) x[j] = level<N>(x[j], is, mn);
    __syncthreads();
    if ((g & 1) == 0)
        for (int j = 0; j < 32; ++j) b[(BITS == 4 ? 16 : 48) + 16 * g + j] = (uint8_t) (((int) xs[me][j] & 15) | (((int) xs[me + 1][j] & 15) << 4));
    if (BITS == 5)
        for (int j = g; j < 32; j += 8) {
            int h = 0;
            for (int q = 0; q < 8; ++q) h |= ((int) xs[me - g + q][j] >> 4) << q;
            b[16 + j] = (uint8_t) h;
        }
    int sa[8], ma[8];
    for (int q = 0; q < 8; ++q) {
        sa[q] = __shfl_sync(0xffffffffu, ks, (me & 24) + q);
        ma[q] = __shfl_sync(0xffffffffu, km, (me & 24) + q);
    }
    if (g == 0) {
        ((__half*) b)[0] = __float2half_rn(kd);
        ((__half*) b)[1] = __float2half_rn(kdm);
        for (int q = 0; q < 4; ++q) {
            b[4 + q] = (uint8_t) (sa[q] | (sa[q + 4] >> 4) << 6);
            b[8 + q] = (uint8_t) (ma[q] | (ma[q + 4] >> 4) << 6);
            b[12 + q] = (uint8_t) ((sa[q + 4] & 15) | (ma[q + 4] & 15) << 4);
        }
    }
}

}  // namespace

extern "C" int ns_llm_glm5next_requant(ns_gpu* g, int from, const void* src, const float* imatrix, int64_t rows, int64_t cols, int to, void* dst) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (rows <= 0) return 0;
    if ((to != nsq::Q4_K && to != nsq::Q5_K) || (from != nsq::Q8_0 && from != nsq::Q6_K) || cols % 256 != 0)
        return ns_fail("ns_llm_glm5next_requant: Q8_0 or Q6_K (8, 14) to Q4_K or Q5_K (12, 13), rows of whole blocks of 256, not " + std::to_string(from) + " to " + std::to_string(to));
    const int64_t n = rows * cols / 32;
    const unsigned blocks = (unsigned) ((n + TB - 1) / TB);
    const auto* s = (const uint8_t*) src;
    auto* d = (uint8_t*) dst;
    const int gc = (int) (cols / 32);
    if (from == nsq::Q8_0) {
        if (to == nsq::Q4_K) requant_k<4, nsq::Q8_0><<<blocks, TB, 0, g->q>>>(s, imatrix, n, gc, d);
        else requant_k<5, nsq::Q8_0><<<blocks, TB, 0, g->q>>>(s, imatrix, n, gc, d);
    } else {
        if (to == nsq::Q4_K) requant_k<4, nsq::Q6_K><<<blocks, TB, 0, g->q>>>(s, imatrix, n, gc, d);
        else requant_k<5, nsq::Q6_K><<<blocks, TB, 0, g->q>>>(s, imatrix, n, gc, d);
    }
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}
