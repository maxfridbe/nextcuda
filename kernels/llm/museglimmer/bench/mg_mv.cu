// mg_mv.cu - AN EXPERIMENT, NOT BUILT (kernels/build.sh compiles llm/<kind>/*.cu only): Muse Glimmer's products for 1
// to 32 rows, row-count invariant (a row's result the same bits however many rows share the pass), meant to replace the
// tile products in plain decode and the verify pass alike. Measured 2026-12-24 on the RTX A5000 laptop card against the
// tile products (bench/README.md): about even at 1-8 rows, behind at 16-32 under the card's sustained power cap, so not
// wired in. Two kernels, each its own numerics:
//   mma_k (ns_mg_mv): int8 tensor cores, the activation int8 a scale a 32 (Q8_1's numerics, planar), each piece's sums
//         scaled on their own and added in K order - the decode products' accuracy;
//   hv_k (ns_mg_hv): half tensor cores, the weights decoded to halves with their scales, the activation halves (each row
//         times a power of two that keeps it in range), f32 sums in the tensor cores - 15x closer to the exact product
//         than either int8 path, no per-piece float work, but a heavier decode.
// What is below the line is the experiment as measured; the notes in bench/README.md say what each change bought.
//
#include "ns.h"
#include "ns_internal.hpp"
#include "mg.h"
#include "nh_blocks.cuh"

#include <cuda_fp16.h>
#include <cstdint>
#include <string>

extern "C" {
/* y [nt][n_out] = W [n_out][n_in] (its GGUF blocks) . activation row t, 1 <= nt <= 32, n_in a multiple of 256: each
 * block read once for every row; a row's result the same bits whatever nt. The activation: ns_mg_mv_quantize's rows
 * (ns_mg_mv_xq_bytes; xq 16-byte aligned). A shape ns_mg_mv_split says splits K needs ns_mg_mv_scratch floats of scratch and ns_mg_mv_counts int32
 * counts, zero before the first call (each call leaves them zero). Types: ns_mg_mv_supported (not Q2_K). */
int ns_mg_mv_supported(int type);
int ns_mg_mv_split(int64_t n_in, int64_t n_out);
int64_t ns_mg_mv_scratch(int64_t n_in, int64_t n_out, int64_t nt);
int64_t ns_mg_mv_counts(int64_t n_out);
size_t ns_mg_mv_xq_bytes(int64_t K, int64_t nt);
int ns_mg_mv_quantize(ns_gpu* g, const float* x, int64_t nt, int64_t K, void* xq);
int ns_mg_mv(ns_gpu* g, int type, const void* w, const void* xq, float* y, int64_t n_in, int64_t n_out, int64_t nt, float* part, int32_t* count);
/* (kept for the bench's calls; does nothing now the walk kernel is gone) */
int ns_mg_mv_mode(int mode, int mma_from);
/* a test: how many of a matrix's npieces pieces of 32 values the products decode differently from nh_blocks.cuh */
int64_t ns_mg_mv_dec_check(ns_gpu* g, int type, const void* w, int64_t npieces);
/* the same products on the half tensor cores: the weights' pieces decoded to halves with their scales, the activation
 * rows halves (ns_mg_hv_quantize: each row times a power of two that keeps it in range, undone on the result), the sums
 * f32 in the tensor cores in K order - a row's result the same bits whatever nt. Scratch, counts and split as ns_mg_mv */
size_t ns_mg_hv_xbytes(int64_t K, int64_t nt);
/* a test: how many halves of a matrix's npieces pieces the half products decode otherwise than nh_blocks.cuh's values
 * rounded once */
int64_t ns_mg_hv_dec_check(ns_gpu* g, int type, const void* w, int64_t npieces);
int ns_mg_hv_quantize(ns_gpu* g, const float* x, int64_t nt, int64_t K, void* xh);
int ns_mg_hv(ns_gpu* g, int type, const void* w, const void* xh, float* y, int64_t n_in, int64_t n_out, int64_t nt, float* part, int32_t* count);
}

// the types the products take (a bench may narrow them)
#ifndef MG_MV_TYPES
#define MG_MV_TYPES(X) NSQ_TYPES(X)
#endif

namespace {

using nsq::Fmt;
using nsq::Sub;

constexpr int GROUP = 64;   // output rows a row group (a block of either kernel; the split's unit)
constexpr int PIECES = 8;   // pieces of 32 a step
constexpr int PH = 2;       // pieces mma_k decodes at a time
constexpr int AW = 20;      // a decoded tile row's words
constexpr int MAXT = 32;
constexpr int XROW = 400;   // a staged activation row: 256 int8 (+16, the B fragments' banks), then 8 float4


// a step's bytes of one row (256 values), and the 16-byte chunks that cover them from the chunk their start is in
// (blocks are 2-byte aligned: the start at most 14 bytes into its chunk)
template<int T> struct Step {
    static constexpr int bytes = Fmt<T>::bytes * (256 / Fmt<T>::qk);
    static constexpr int chunks = (bytes + 14 + 15) / 16;
};

template<int T> constexpr bool supported() { return Fmt<T>::mins != 2; }


// an integer below 2^22 in magnitude as a float, exactly - (float) i without the conversion unit (a quarter of the
// float rate on sm_86: the many-row products' bottleneck)
__device__ __forceinline__ float i2f(int i) { return __fsub_rn(__int_as_float(0x4B400000 + i), 12582912.f); }

// a piece's float term: i0, i1 the integer dots of its halves (16 values each); xf the activation piece's {scale,
// scale x int8 sum, values' sum}
template<int T> __device__ __forceinline__ float term(int i0, int i1, float s0, float s1, float m0, float4 xf) {
    float r;
    if (nsq::Halves<T>::v) r = __fmul_rn(xf.x, __fmaf_rn(s1, i2f(i1), __fmul_rn(s0, i2f(i0))));
    else r = __fmul_rn(xf.x, __fmul_rn(s0, i2f(i0 + i1)));
    if (Fmt<T>::mins == 1) r = __fmaf_rn(m0, xf.z, r);
    if (Fmt<T>::mins == 3) r = __fadd_rn(r, __fmul_rn(m0, xf.y));
    return r;
}

// ---- decoding a piece with the i-quants' codebook in shared memory (from the global one a warp's 32 lookups land on
// up to 16 lines of L1; from shared memory on a few banks' worth). Tab<T>: the codebook's words (0: the type has
// none here, nsq::sub reads it)
template<int T> struct Tab { static constexpr int words = 0; };
template<> struct Tab<nsq::IQ3_S> { static constexpr int words = 512; };
template<> struct Tab<nsq::IQ3_XXS> { static constexpr int words = 256; };
template<> struct Tab<nsq::IQ2_S> { static constexpr int words = 2048; };

template<int T> __device__ __forceinline__ const uint32_t* tab_src() {
    if constexpr (T == nsq::IQ3_S) return nsq_iq3s_grid;
    else if constexpr (T == nsq::IQ3_XXS) return nsq_iq3xxs_grid;
    else if constexpr (T == nsq::IQ2_S) return (const uint32_t*) nsq_iq2s_grid;
    else return nullptr;
}
// the block's threads copy the codebook in (the caller syncs)
template<int T> __device__ __forceinline__ void tab_load(uint32_t* tab) {
    if constexpr (Tab<T>::words > 0) {
        const uint32_t* g = tab_src<T>();
        for (int i = threadIdx.x; i < Tab<T>::words; i += blockDim.x) tab[i] = g[i];
    }
}

// 4 codebook magnitudes (bytes, none 0) with the signs of 4 bits (bit j: byte j negative): a negated byte is
// (v ^ 0xff) + 1, which never carries into the next byte while v > 0 - nsq::signed4's values in 6 operations
__device__ __forceinline__ int sgn4(uint32_t v, uint32_t bits) {
    const uint32_t m = ((bits & 15) * 0x00204081u) & 0x01010101u;
    return (int) ((v ^ (m * 0xffu)) + m);
}

// the same values as nsq::sub<T>, the codebook read from tab
template<int T> __device__ __forceinline__ void dec(const uint8_t* b, int s, Sub& o, const uint32_t* tab) {
    using namespace nsq;
    if constexpr (T == IQ3_S) {
        const uint32_t qh = b[66 + s];
        o.s0 = o.s1 = half_at(b) * i2f(1 + 2 * ((b[106 + s / 2] >> (4 * (s & 1))) & 15));
        o.m0 = o.m1 = 0.f;
        const uint32_t q[2] = {u32_at(b + 2 + 8 * s), u32_at(b + 6 + 8 * s)}, signs = u32_at(b + 74 + 4 * s);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t sg = signs >> (8 * l);
            const uint32_t w = q[l / 2] >> (16 * (l & 1));
            const int i1 = (w & 255) | ((qh << (8 - 2 * l)) & 256);
            const int i2 = ((w >> 8) & 255) | ((qh << (7 - 2 * l)) & 256);
            o.v[2 * l] = sgn4(tab[i1], sg);
            o.v[2 * l + 1] = sgn4(tab[i2], sg >> 4);
        }
    } else if constexpr (T == IQ3_XXS) {
        const uint32_t aux = u32_at(b + 66 + 4 * s);
        o.s0 = o.s1 = half_at(b) * (0.5f + i2f((int) (aux >> 28))) * 0.5f;
        o.m0 = o.m1 = 0.f;
        const uint32_t q[2] = {u32_at(b + 2 + 8 * s), u32_at(b + 6 + 8 * s)};
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t sg = signs7(aux >> (7 * l));
            const uint32_t w = q[l / 2] >> (16 * (l & 1));
            o.v[2 * l] = sgn4(tab[w & 255], sg);
            o.v[2 * l + 1] = sgn4(tab[(w >> 8) & 255], sg >> 4);
        }
    } else if constexpr (T == IQ2_S) {
        const float d = half_at(b);
        const int sc = b[74 + s], qh = b[66 + s];
        o.s0 = d * (0.5f + i2f(sc & 15)) * 0.25f;
        o.s1 = d * (0.5f + i2f(sc >> 4)) * 0.25f;
        o.m0 = o.m1 = 0.f;
        const uint32_t qs = u32_at(b + 2 + 4 * s), sg = u32_at(b + 34 + 4 * s);
        const uint2* t2 = (const uint2*) tab;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int i = ((qs >> (8 * l)) & 255) | ((qh << (8 - 2 * l)) & 0x300);
            const uint2 g = t2[i];
            o.v[2 * l] = sgn4(g.x, sg >> (8 * l));
            o.v[2 * l + 1] = sgn4(g.y, sg >> (8 * l + 4));
        }
    } else {
        (void) tab;
        nsq::sub<T>(b, s, o);
    }
}

// every piece of rows [0, n) decoded by dec and by nsq::sub: the count of pieces that differ (a test)
template<int T> __global__ void dec_check_k(const uint8_t* w, int64_t npieces, int* bad) {
    __shared__ uint32_t tab[Tab<T>::words > 0 ? Tab<T>::words : 1];
    tab_load<T>(tab);
    __syncthreads();
    constexpr int spb = Fmt<T>::qk / 32;
    for (int64_t j = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; j < npieces; j += (int64_t) gridDim.x * blockDim.x) {
        const uint8_t* b = w + (j / spb) * Fmt<T>::bytes;
        Sub x, y;
        dec<T>(b, (int) (j % spb), x, tab);
        nsq::sub<T>(b, (int) (j % spb), y);
        bool d = x.s0 != y.s0 || x.s1 != y.s1 || x.m0 != y.m0;
        for (int k = 0; k < 8; ++k) d |= x.v[k] != y.v[k];
        if (d) atomicAdd(bad, 1);
    }
}

__device__ __forceinline__ unsigned smem_addr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_wait1() { asm volatile("cp.async.wait_group 1;\n" ::); }

// a step of the pass's activation rows into dst [nt][XROW]: 16 chunks of int8 and 8 of float4 a row
__device__ __forceinline__ void fetch_x(uint8_t* dst, const int8_t* xq, int n_in, int nt, int st) {
    const size_t xrow = (size_t) n_in + n_in / 2;
    for (int k = threadIdx.x; k < nt * 24; k += blockDim.x) {
        const int t = k / 24, c = k % 24;
        const int8_t* r = xq + (size_t) t * xrow;
        if (c < 16) cp16(dst + t * XROW + 16 * c, r + (size_t) st * 256 + 16 * c);
        else cp16(dst + t * XROW + 272 + 16 * (c - 16), r + n_in + (size_t) st * 128 + 16 * (c - 16));
    }
}

// after a split's partial sums are written: the row group's results, by the last of its blocks to finish (split order)
__device__ void finish(float* __restrict__ y, float* __restrict__ part, int* __restrict__ count, int n_out, int nt, int split, int* last, int group = GROUP) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) *last = atomicAdd(&count[blockIdx.x], 1) == split - 1;
    __syncthreads();
    if (!*last) return;
    __threadfence();
    const size_t plane = (size_t) nt * n_out;
    const int r0 = blockIdx.x * group;
    for (int i = threadIdx.x; i < nt * group; i += blockDim.x) {
        const int t = i / group, r = r0 + i % group;
        if (r >= n_out) continue;
        const size_t o = (size_t) t * n_out + r;
        float v = __ldcg(part + o);
        for (int k = 1; k < split; ++k) v = __fadd_rn(v, __ldcg(part + k * plane + o));
        y[o] = v;
    }
    if (threadIdx.x == 0) count[blockIdx.x] = 0;
}

// ---- a warp's R rows, a step (256 values) at a time: read whole in 16-byte pieces (lane-consecutive along a row:
// coalesced) into registers a step ahead, then into the warp's shared rows realigned - a row's step starts at byte
// 12 or 14 of its shared row (blocks are 2-byte aligned), the rows an odd count of words apart, so lanes reading their
// rows at the same offset meet in no bank
template<int T, int R> struct Stage {
    static constexpr int chunks = Step<T>::chunks;
    static constexpr int rw = chunks * 4 + 3;                    // a row's words in shared memory (odd)
    static constexpr int per = (R * chunks + 31) / 32;           // 16-byte loads a lane a step
    const uint8_t* w;
    size_t rb;
    int row0, rlast, lane;
    int4 nx[per];
    __device__ __forceinline__ uintptr_t start(int r, int st) const {
        return (uintptr_t) (w + (size_t) (row0 + min(r, rlast)) * rb + (size_t) st * Step<T>::bytes);
    }
    __device__ __forceinline__ void load(int st) {
#pragma unroll
        for (int i = 0; i < per; ++i) {
            const int q = lane + 32 * i;
            if (q < R * chunks) nx[i] = __ldg((const int4*) ((start(q / chunks, st) & ~(uintptr_t) 15) + 16 * (q % chunks)));
        }
    }
    __device__ __forceinline__ void store(uint32_t* sm, int st) const {
#pragma unroll
        for (int i = 0; i < per; ++i) {
            const int q = lane + 32 * i;
            if (q < R * chunks) {
                const int r = q / chunks;
                uint32_t* d = sm + r * rw + 4 * (q % chunks) + 3 - (int) ((start(r, st) & 15) >> 2);
                d[0] = (uint32_t) nx[i].x;
                d[1] = (uint32_t) nx[i].y;
                d[2] = (uint32_t) nx[i].z;
                d[3] = (uint32_t) nx[i].w;
            }
        }
    }
    // row r's step in shared memory
    __device__ __forceinline__ const uint8_t* row(const uint32_t* sm, int r, int st) const {
        return (const uint8_t*) (sm + r * rw) + 12 + (start(r, st) & 3);
    }
};

// ---- mma_k: 4 warps, 16 rows a warp (64 rows a block)
__device__ __forceinline__ void mma16(int (&c)[4], int a0, int a1, int b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                 : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                 : "r"(a0), "r"(a1), "r"(b), "r"(0), "r"(0), "r"(0), "r"(0));
}
__device__ __forceinline__ void mma32(int (&c)[4], int a0, int a1, int a2, int a3, int b0, int b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));
}

// a warp's decoded tile: 16 rows of PH pieces (20 words a row: the A fragments' reads and the 16-byte stores meet in
// no bank) and their scales (3 float4 a row, one spare: the same)
struct Tile {
    int aq[16][AW];
    float4 as[16][3];
};

// shared memory of mma_k<T, NT>: two steps of NT x 8 activation rows
template<int NT> constexpr size_t mma_smem() { return 2 * (size_t) NT * 8 * XROW; }

template<int T, int NT>
__global__ void __launch_bounds__(128) mma_k(const uint8_t* __restrict__ w, size_t rb, const int8_t* __restrict__ xq,
                                             float* __restrict__ y, int n_in, int n_out, int nt, int split, float* __restrict__ part, int* __restrict__ count) {
    using G = Stage<T, 16>;
    extern __shared__ __align__(16) uint8_t dyn[];
    constexpr size_t XB = (size_t) NT * 8 * XROW;
    __shared__ uint32_t raw[4][16 * G::rw];
    __shared__ Tile tile[4];
    __shared__ uint32_t tab[Tab<T>::words > 0 ? Tab<T>::words : 1];
    __shared__ int last;
    tab_load<T>(tab);
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int g = lane >> 2, kq = lane & 3;
    const int row0 = blockIdx.x * GROUP + wp * 16;
    constexpr int spb = Fmt<T>::qk / 32;
    const int nstep = n_in / 256;
    const int s = blockIdx.y;
    const int st0 = (int) ((int64_t) nstep * s / split), st1 = (int) ((int64_t) nstep * (s + 1) / split);
    const int rlast = min(15, n_out - 1 - row0);
    const int dr = lane & 15;
    float acc[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[n][e] = 0.f;
    // activation rows past nt: zero (both buffers), never fetched
    for (int i = threadIdx.x; i < 2 * (NT * 8 - nt) * (XROW / 4); i += blockDim.x) {
        const int bsel = i / ((NT * 8 - nt) * (XROW / 4)), k = i % ((NT * 8 - nt) * (XROW / 4));
        ((int*) (dyn + bsel * XB + (size_t) nt * XROW))[k] = 0;
    }
    // the weights two steps ahead in registers (two sets, the loop taken two steps at a time), the activation one
    G ga{w, rb, row0, max(rlast, 0), lane}, gb{w, rb, row0, max(rlast, 0), lane};
    if (st0 < st1) {
        if (rlast >= 0) ga.load(st0);
        fetch_x(dyn + (st0 & 1) * XB, xq, n_in, nt, st0);
    }
    if (st0 + 1 < st1 && rlast >= 0) gb.load(st0 + 1);
    cp_commit();
    Tile& tl = tile[wp];
    uint32_t* sm = raw[wp];
    auto one = [&](int st, G& gs) {
        if (st + 1 < st1) fetch_x(dyn + ((st + 1) & 1) * XB, xq, n_in, nt, st + 1);
        cp_commit();
        __syncwarp();
        gs.store(sm, st);
        __syncwarp();
        if (st + 2 < st1 && rlast >= 0) gs.load(st + 2);
        cp_wait1();
        __syncthreads();
        const uint8_t* xs = dyn + (st & 1) * XB;
        const uint8_t* rbytes = gs.row(sm, dr, st);
#pragma unroll 1
        for (int ph = 0; ph < PIECES / PH; ++ph) {
            {
                const int q = lane >> 4, j = ph * PH + q;
                Sub sb;
#ifdef MV_SKIP_DEC
                { const int z = rbytes[j * 8 + 2]; for (int k = 0; k < 8; ++k) sb.v[k] = z + k; sb.s0 = sb.s1 = 1.f; sb.m0 = sb.m1 = 0.f; }
#else
                dec<T>(rbytes + (size_t) (j / spb) * Fmt<T>::bytes, j % spb, sb, tab);
#endif
                *(int4*) &tl.aq[dr][q * 8] = make_int4(sb.v[0], sb.v[1], sb.v[2], sb.v[3]);
                *(int4*) &tl.aq[dr][q * 8 + 4] = make_int4(sb.v[4], sb.v[5], sb.v[6], sb.v[7]);
                tl.as[dr][q] = make_float4(sb.s0, sb.s1, sb.m0, 0.f);
            }
            __syncwarp();

#pragma unroll
            for (int q = 0; q < PH; ++q) {
                const int p = ph * PH + q;
                const int a0 = tl.aq[g][q * 8 + kq], a1 = tl.aq[g + 8][q * 8 + kq];
                const int a2 = tl.aq[g][q * 8 + 4 + kq], a3 = tl.aq[g + 8][q * 8 + 4 + kq];
                const float4 sc[2] = {tl.as[g][q], tl.as[g + 8][q]};
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const int* bq = (const int*) (xs + (n * 8 + g) * XROW + 32 * p);
                    const int blo = bq[kq], bhi = bq[4 + kq];
                    int lo[4], hi[4] = {0, 0, 0, 0};
                    if (nsq::Halves<T>::v) {
                        mma16(lo, a0, a1, blo);
                        mma16(hi, a2, a3, bhi);
                    } else {
                        mma32(lo, a0, a1, a2, a3, blo, bhi);
                    }
                    const float4 f[2] = {*(const float4*) (xs + (n * 8 + 2 * kq) * XROW + 272 + 16 * p),
                                         *(const float4*) (xs + (n * 8 + 2 * kq + 1) * XROW + 272 + 16 * p)};
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float4 c = sc[e >> 1];
                        acc[n][e] = __fadd_rn(acc[n][e], term<T>(lo[e], hi[e], c.x, c.y, c.z, f[e & 1]));
                    }
                }
            }
            __syncwarp();
        }
        __syncthreads();
    };
    for (int st = st0; st < st1; st += 2) {
        one(st, ga);
        if (st + 1 < st1) one(st + 1, gb);
    }
    if (split == 1) {
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int r = row0 + g + 8 * (e >> 1), t = n * 8 + 2 * kq + (e & 1);
                if (r < n_out && t < nt) y[(size_t) t * n_out + r] = acc[n][e];
            }
        return;
    }
    const size_t plane = (size_t) nt * n_out;
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int r = row0 + g + 8 * (e >> 1), t = n * 8 + 2 * kq + (e & 1);
            if (r < n_out && t < nt) part[s * plane + (size_t) t * n_out + r] = acc[n][e];
        }
    finish(y, part, count, n_out, nt, split, &last);
}

// x [nt][K] -> int8 [nt][K] (a piece's largest magnitude / 127, rounded half away from zero, as Q8_1) and a float4 a
// piece {scale, scale x the int8 sum, the values' sum, 0}: a warp a piece
__global__ void quant_k(const float* __restrict__ x, int8_t* __restrict__ xq, int64_t K, int64_t npieces) {
    const int64_t b = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (b >= npieces) return;
    const float v = x[b * 32 + lane];
    float amax = fabsf(v), sum = v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = amax / 127.f;
    const int iv = amax == 0.f ? 0 : (int) roundf(v / d);
    const int64_t t = b / (K / 32), p = b % (K / 32);
    int8_t* row = xq + t * (K + K / 2);
    row[p * 32 + lane] = (int8_t) iv;
    int is = iv;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) is += __shfl_xor_sync(0xffffffffu, is, o);
    if (lane == 0) ((float4*) (row + K))[p] = make_float4(d, __fmul_rn(d, (float) is), sum, 0.f);
}

// ---- hv_k: the products on the half tensor cores (mma.m16n8k16, f32 sums). A piece's 32 values decoded with their
// scales into halves (scale x value + offset, one rounding), the activation rows halves (xh_k: each row times a power of
// two that keeps it inside the half range, undone on the result - exact), the sums kept in the mma's f32 accumulators
// piece after piece in K order: no per-piece float work at all. 4 warps, 16 rows a warp (64 rows a block); each lane
// decodes one (row, piece) of two pieces into the warp's tile, the warp multiplies them by every 8 activation rows
constexpr int TS = 72;      // a tile row's halves (2 pieces + 8: ldmatrix's 8 rows and the 16-byte stores on distinct banks)
constexpr int XH = 528;     // a staged activation row's bytes (256 halves + 16: the same)

__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_addr(p)));
}
__device__ __forceinline__ void hmma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// the half products' tables in shared memory: IQ3_S its codebook as halves (512 x 4) and the sign masks of 4 values
// (16 x 2 words: bit 15 / 31 of a half pair), IQ3_XXS its codebook as halves (256 x 4) and the masks of a 7-bit sign
// code's 8 values (128 x 4 words, the eighth sign the parity); the rest Tab's (or none)
template<int T> struct HTab { static constexpr int words = Tab<T>::words; };
template<> struct HTab<nsq::IQ3_S> { static constexpr int words = 512; };
template<> struct HTab<nsq::IQ3_XXS> { static constexpr int words = 256 * 2 + 128 * 4; };

__device__ __forceinline__ uint32_t half2_bits(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *(const uint32_t*) &h;
}
// a pair of sign bits (bit 0: the low half) as the halves' sign bits
__device__ __forceinline__ uint32_t sign_pair(uint32_t b) { return ((b & 1) << 15) | ((b & 2) << 30); }

template<int T> __device__ __forceinline__ void htab_load(uint32_t* tab) {
    if constexpr (T == nsq::IQ3_S || T == nsq::IQ3_XXS) {
        constexpr int n = T == nsq::IQ3_S ? 512 : 256;
        const uint32_t* g = tab_src<T>();
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const uint32_t e = g[i];
            if constexpr (T == nsq::IQ3_S) {
                tab[i] = e;
            } else {
                tab[2 * i] = half2_bits((float) (e & 255), (float) ((e >> 8) & 255));
                tab[2 * i + 1] = half2_bits((float) ((e >> 16) & 255), (float) (e >> 24));
            }
        }
        if constexpr (T == nsq::IQ3_XXS) {
            for (int i = threadIdx.x; i < 128; i += blockDim.x) {
                const uint32_t k = nsq::signs7(i);
#pragma unroll
                for (int j = 0; j < 4; ++j) tab[2 * n + 4 * i + j] = sign_pair(k >> (2 * j));
            }
        }
    } else {
        tab_load<T>(tab);
    }
}

// piece s of the block at b as 32 halves (16 words, values in order): scale x value + offset, rounded once (the
// i-quants with a half codebook: magnitude x scale rounded, then the sign - the same)
template<int T> __device__ __forceinline__ void hdec(const uint8_t* b, int s, uint32_t (&h)[16], const uint32_t* tab) {
    using namespace nsq;
    if constexpr (T == IQ3_S) {
        // magnitudes (bytes 1 .. 15) as 1024 + m (a half's low mantissa bits), times the scale less 1024 x the scale
        // in one rounding (1024 x scale exact: a power of two), then the signs
        const uint32_t qh = b[66 + s];
        const float sf = half_at(b) * i2f(1 + 2 * ((b[106 + s / 2] >> (4 * (s & 1))) & 15));
        const __half2 S = __float2half2_rn(sf), N = __float2half2_rn(-1024.f * __half2float(__low2half(S)));
        const uint32_t q[2] = {u32_at(b + 2 + 8 * s), u32_at(b + 6 + 8 * s)}, signs = u32_at(b + 74 + 4 * s);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t w = q[l / 2] >> (16 * (l & 1));
            const int i1 = (w & 255) | ((qh << (8 - 2 * l)) & 256);
            const int i2 = ((w >> 8) & 255) | ((qh << (7 - 2 * l)) & 256);
            const uint32_t m1 = tab[i1], m2 = tab[i2];
            // the signs as the halves' sign bits (computed: a table of them in shared memory measured slower)
            const uint2 s1 = make_uint2(sign_pair(signs >> (8 * l)), sign_pair(signs >> (8 * l + 2)));
            const uint2 s2 = make_uint2(sign_pair(signs >> (8 * l + 4)), sign_pair(signs >> (8 * l + 6)));
            const uint32_t e0 = __byte_perm(m1, 0x64646464u, 0x4140), e1 = __byte_perm(m1, 0x64646464u, 0x4342);
            const uint32_t e2 = __byte_perm(m2, 0x64646464u, 0x4140), e3 = __byte_perm(m2, 0x64646464u, 0x4342);
            const __half2 p0 = __hfma2(*(const __half2*) &e0, S, N), p1 = __hfma2(*(const __half2*) &e1, S, N);
            const __half2 p2 = __hfma2(*(const __half2*) &e2, S, N), p3 = __hfma2(*(const __half2*) &e3, S, N);
            h[4 * l] = *(const uint32_t*) &p0 ^ s1.x;
            h[4 * l + 1] = *(const uint32_t*) &p1 ^ s1.y;
            h[4 * l + 2] = *(const uint32_t*) &p2 ^ s2.x;
            h[4 * l + 3] = *(const uint32_t*) &p3 ^ s2.y;
        }
    } else if constexpr (T == IQ3_XXS) {
        const uint32_t aux = u32_at(b + 66 + 4 * s);
        const __half2 S = __float2half2_rn(half_at(b) * (0.5f + i2f((int) (aux >> 28))) * 0.5f);
        const uint32_t q[2] = {u32_at(b + 2 + 8 * s), u32_at(b + 6 + 8 * s)};
        const uint2* mag = (const uint2*) tab;
        const uint4* sgn = (const uint4*) (tab + 512);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t w = q[l / 2] >> (16 * (l & 1));
            const uint2 m1 = mag[w & 255], m2 = mag[(w >> 8) & 255];
            const uint4 sg = sgn[(aux >> (7 * l)) & 127];
            const __half2 p0 = __hmul2(*(const __half2*) &m1.x, S), p1 = __hmul2(*(const __half2*) &m1.y, S);
            const __half2 p2 = __hmul2(*(const __half2*) &m2.x, S), p3 = __hmul2(*(const __half2*) &m2.y, S);
            h[4 * l] = *(const uint32_t*) &p0 ^ sg.x;
            h[4 * l + 1] = *(const uint32_t*) &p1 ^ sg.y;
            h[4 * l + 2] = *(const uint32_t*) &p2 ^ sg.z;
            h[4 * l + 3] = *(const uint32_t*) &p3 ^ sg.w;
        }
    } else if constexpr (T == Q4_K || T == Q5_K) {
        int sc, m;
        scale_min_k4(b + 4, s, sc, m);
        const __half2 S = __float2half2_rn(half_at(b) * (float) sc);
        const __half2 M = __float2half2_rn(-half_at(b + 2) * (float) m);
        const __half2 bias = __float2half2_rn(1024.f);
        uint32_t q[8];
        words8(b + (T == Q4_K ? 16 : 48) + 32 * (s / 2), q);
        uint32_t qh[8];
        if constexpr (T == Q5_K) words8(b + 16, qh);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t v = (q[i] >> (4 * (s & 1))) & 0x0f0f0f0fu;
            if constexpr (T == Q5_K) v |= ((qh[i] >> s) & 0x01010101u) << 4;
            const uint32_t lo = __byte_perm(v, 0x64646464u, 0x4140), hi = __byte_perm(v, 0x64646464u, 0x4342);
            const __half2 rlo = __hfma2(__hsub2(*(const __half2*) &lo, bias), S, M);
            const __half2 rhi = __hfma2(__hsub2(*(const __half2*) &hi, bias), S, M);
            h[2 * i] = *(const uint32_t*) &rlo;
            h[2 * i + 1] = *(const uint32_t*) &rhi;
        }
    } else {
        Sub sb;
        dec<T>(b, s, sb, tab);
        const __half2 bias = __float2half2_rn(1152.f);
        const __half2 sc[2] = {__float2half2_rn(sb.s0), __float2half2_rn(sb.s1)};
        const __half2 of[2] = {__float2half2_rn(sb.m0), __float2half2_rn(sb.m1)};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t u = (uint32_t) sb.v[i] ^ 0x80808080u;   // value + 128, a byte each
            const uint32_t lo = __byte_perm(u, 0x64646464u, 0x4140), hi = __byte_perm(u, 0x64646464u, 0x4342);   // 1024 + byte
            const __half2 qlo = __hsub2(*(const __half2*) &lo, bias), qhi = __hsub2(*(const __half2*) &hi, bias);
            __half2 rlo, rhi;
            if (Fmt<T>::mins != 0) {
                rlo = __hfma2(qlo, sc[i / 4], of[i / 4]);
                rhi = __hfma2(qhi, sc[i / 4], of[i / 4]);
            } else {
                rlo = __hmul2(qlo, sc[i / 4]);
                rhi = __hmul2(qhi, sc[i / 4]);
            }
            h[2 * i] = *(const uint32_t*) &rlo;
            h[2 * i + 1] = *(const uint32_t*) &rhi;
        }
    }
}

// every piece decoded by hdec and by nsq::sub then rounded the generic way: the count of halves that differ (a test)
template<int T> __global__ void hdec_check_k(const uint8_t* w, int64_t npieces, int* bad) {
    __shared__ uint32_t tab[HTab<T>::words > 0 ? HTab<T>::words : 1];
    htab_load<T>(tab);
    __syncthreads();
    constexpr int spb = Fmt<T>::qk / 32;
    for (int64_t j = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; j < npieces; j += (int64_t) gridDim.x * blockDim.x) {
        const uint8_t* b = w + (j / spb) * Fmt<T>::bytes;
        uint32_t h[16];
        hdec<T>(b, (int) (j % spb), h, tab);
        Sub y;
        nsq::sub<T>(b, (int) (j % spb), y);
        int d = 0;
        for (int k = 0; k < 32; ++k) {
            const int8_t q = (int8_t) (y.v[k / 4] >> (8 * (k % 4)));
            const bool hi = k >= 16;
            const __half2 sc = __float2half2_rn(hi ? y.s1 : y.s0), of = __float2half2_rn(hi ? y.m1 : y.m0);
            const __half want = Fmt<T>::mins != 0 ? __hfma(__float2half_rn((float) q), sc.x, of.x) : __hmul(__float2half_rn((float) q), sc.x);
            const uint16_t got = (uint16_t) (h[k / 2] >> (16 * (k & 1)));
            d += got != *(const uint16_t*) &want;
        }
        if (d) atomicAdd(bad, d);
    }
}

// a step of the pass's half activation rows into dst [nt][XH]: 32 chunks a row
__device__ __forceinline__ void fetch_xh(uint8_t* dst, const uint8_t* xh, int n_in, int nt, int st) {
    const size_t xrow = (size_t) n_in * 2 + 16;
    for (int k = threadIdx.x; k < nt * 32; k += blockDim.x) {
        const int t = k >> 5, c = k & 31;
        cp16(dst + t * XH + 16 * c, xh + (size_t) t * xrow + (size_t) st * 512 + 16 * c);
    }
}

template<int NT> constexpr size_t hv_smem() { return 2 * (size_t) NT * 8 * XH; }

template<int T, int NT, int HW>
__global__ void __launch_bounds__(32 * HW) hv_k(const uint8_t* __restrict__ w, size_t rb, const uint8_t* __restrict__ xh,
                                            float* __restrict__ y, int n_in, int n_out, int nt, int split, float* __restrict__ part, int* __restrict__ count) {
    using G = Stage<T, 16>;
    extern __shared__ __align__(16) uint8_t dyn[];
    constexpr size_t XB = (size_t) NT * 8 * XH;
    __shared__ uint32_t raw[HW][16 * G::rw];
    __shared__ __align__(16) __half tile[HW][16 * TS];
    __shared__ uint32_t tab[HTab<T>::words > 0 ? HTab<T>::words : 1];
    __shared__ int last;
    htab_load<T>(tab);
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int g = lane >> 2, kq = lane & 3;
    const int row0 = blockIdx.x * 16 * HW + wp * 16;
    constexpr int spb = Fmt<T>::qk / 32;
    const int nstep = n_in / 256;
    const int s = blockIdx.y;
    const int st0 = (int) ((int64_t) nstep * s / split), st1 = (int) ((int64_t) nstep * (s + 1) / split);
    const int rlast = min(15, n_out - 1 - row0);
    const int dr = lane & 15, dq = lane >> 4;
    float acc[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[n][e] = 0.f;
    for (int i = threadIdx.x; i < 2 * (NT * 8 - nt) * (XH / 4); i += blockDim.x) {
        const int bsel = i / ((NT * 8 - nt) * (XH / 4)), k = i % ((NT * 8 - nt) * (XH / 4));
        ((int*) (dyn + bsel * XB + (size_t) nt * XH))[k] = 0;
    }
    G gs{w, rb, row0, max(rlast, 0), lane};
    if (st0 < st1) {
        if (rlast >= 0) gs.load(st0);
        fetch_xh(dyn + (st0 & 1) * XB, xh, n_in, nt, st0);
    }
    cp_commit();
    __half* tl = tile[wp];
    uint32_t* sm = raw[wp];
    // this lane's ldmatrix rows: A (the tile) row (lane & 7) + 8 (lane >> 3 & 1), halves 8 (lane >> 4) on; B (the
    // activation) row lane & 7, halves 8 (lane >> 3) on
    const __half* arow = tl + ((lane & 7) + 8 * ((lane >> 3) & 1)) * TS + 8 * (lane >> 4);
    const int brow = (lane & 7) * XH + 16 * (lane >> 3);
    for (int st = st0; st < st1; ++st) {
        if (st + 1 < st1) fetch_xh(dyn + ((st + 1) & 1) * XB, xh, n_in, nt, st + 1);
        cp_commit();
        __syncwarp();
        gs.store(sm, st);
        __syncwarp();
        if (st + 1 < st1 && rlast >= 0) gs.load(st + 1);
        cp_wait1();
        __syncthreads();
        const uint8_t* xs = dyn + (st & 1) * XB;
        const uint8_t* rbytes = gs.row(sm, dr, st);
#pragma unroll 1
        for (int ph = 0; ph < PIECES / 2; ++ph) {
            {
                const int j = ph * 2 + dq;
                uint32_t hv[16];
#ifdef MV_SKIP_DEC
                { const uint32_t z = rbytes[j * 8 + 2] * 0x00010001u; for (int k = 0; k < 16; ++k) hv[k] = z + k; }
#else
                hdec<T>(rbytes + (size_t) (j / spb) * Fmt<T>::bytes, j % spb, hv, tab);
#endif
                uint4* d = (uint4*) (tl + dr * TS + dq * 32);
                d[0] = make_uint4(hv[0], hv[1], hv[2], hv[3]);
                d[1] = make_uint4(hv[4], hv[5], hv[6], hv[7]);
                d[2] = make_uint4(hv[8], hv[9], hv[10], hv[11]);
                d[3] = make_uint4(hv[12], hv[13], hv[14], hv[15]);
            }
            __syncwarp();
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int p = ph * 2 + q;
                uint32_t a0[4], a1[4];
                ldsm4(a0, arow + q * 32);
                ldsm4(a1, arow + q * 32 + 16);
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    uint32_t bq[4];
                    ldsm4(bq, xs + n * 8 * XH + brow + p * 64);
                    hmma(acc[n], a0, bq[0], bq[1]);
                    hmma(acc[n], a1, bq[2], bq[3]);
                }
            }
            __syncwarp();
        }
        __syncthreads();
    }
    // the activation rows' powers of two back on
    const size_t xrow = (size_t) n_in * 2 + 16;
    float sc[NT][2];
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int t = n * 8 + 2 * kq + e;
            sc[n][e] = t < nt ? __ldg((const float*) (xh + (size_t) t * xrow + (size_t) n_in * 2)) : 0.f;
        }
    if (split == 1) {
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int r = row0 + g + 8 * (e >> 1), t = n * 8 + 2 * kq + (e & 1);
                if (r < n_out && t < nt) y[(size_t) t * n_out + r] = __fmul_rn(acc[n][e], sc[n][e & 1]);
            }
        return;
    }
    const size_t plane = (size_t) nt * n_out;
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int r = row0 + g + 8 * (e >> 1), t = n * 8 + 2 * kq + (e & 1);
            if (r < n_out && t < nt) part[s * plane + (size_t) t * n_out + r] = __fmul_rn(acc[n][e], sc[n][e & 1]);
        }
    finish(y, part, count, n_out, nt, split, &last, 16 * HW);
}

// x [nt][K] -> rows of K halves then a float (2^e, 12 bytes after it unused): each row times 2^-e, e the least that
// brings its largest magnitude under 2^14 (0 for nearly every row), rounded to half. A block a row
__global__ void xh_k(const float* __restrict__ x, uint8_t* __restrict__ xh, int64_t K) {
    const int64_t t = blockIdx.x;
    const float* xr = x + t * K;
    __shared__ float red[32];
    float m = 0.f;
    for (int64_t i = threadIdx.x; i < K; i += blockDim.x) m = fmaxf(m, fabsf(xr[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x < 32) {
        m = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (threadIdx.x == 0) red[0] = m;
    }
    __syncthreads();
    m = red[0];
    int e = 0;
    while (e < 120 && ldexpf(m, -e) >= 16384.f) ++e;
    const float inv = ldexpf(1.f, -e);
    uint8_t* row = xh + t * (K * 2 + 16);
    __half* h = (__half*) row;
    for (int64_t i = threadIdx.x; i < K; i += blockDim.x) h[i] = __float2half_rn(__fmul_rn(xr[i], inv));
    if (threadIdx.x == 0) *(float*) (row + K * 2) = ldexpf(1.f, e);
}

inline bool known_any(int t) {
    switch (t) {
#define MV_K(T) case T: return true;
        MG_MV_TYPES(MV_K)
#undef MV_K
        default: return false;
    }
}

inline bool known(int t) {
    switch (t) {
#define MV_K(T) case T: return supported<T>();
        MG_MV_TYPES(MV_K)
#undef MV_K
        default: return false;
    }
}

// a kernel's dynamic shared memory allowed past 48 KB (the caller keeps a flag a kernel: once)
template<typename K> void allow(K* k, size_t bytes, bool& done) {
    if (!done) {
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes);
        done = true;
    }
}

template<int T, int NT>
void mma_go(dim3 grid, const uint8_t* w, size_t rb, const int8_t* xq, float* y, int n_in, int n_out, int nt, int split, float* part, int* count, cudaStream_t q) {
    constexpr size_t sm = mma_smem<NT>();
    static bool done = false;
    allow(mma_k<T, NT>, sm, done);
    mma_k<T, NT><<<grid, 128, sm, q>>>(w, rb, xq, y, n_in, n_out, nt, split, part, count);
}

#ifndef MV_HW
#define MV_HW 4
#endif
template<int T, int NT>
void hv_go(dim3 grid, const uint8_t* w, size_t rb, const uint8_t* xh, float* y, int n_in, int n_out, int nt, int split, float* part, int* count, cudaStream_t q) {
    constexpr size_t sm = hv_smem<NT>();
    constexpr int HW = MV_HW;
    static bool done = false;
    allow(hv_k<T, NT, HW>, sm, done);
    grid.x = (unsigned) ((n_out + 16 * HW - 1) / (16 * HW));
    hv_k<T, NT, HW><<<grid, 32 * HW, sm, q>>>(w, rb, xh, y, n_in, n_out, nt, split, part, count);
}

template<int T>
void hv_launch(const uint8_t* w, const uint8_t* xh, float* y, int n_in, int n_out, int nt, int split, float* part, int* count, cudaStream_t q) {
    const size_t rb = (size_t) (n_in / Fmt<T>::qk) * Fmt<T>::bytes;
    const dim3 grid((unsigned) ((n_out + GROUP - 1) / GROUP), (unsigned) split);
#define HV_A grid, w, rb, xh, y, n_in, n_out, nt, split, part, count, q
    switch ((nt + 7) / 8) {
        case 1: hv_go<T, 1>(HV_A); break;
        case 2: hv_go<T, 2>(HV_A); break;
        case 3: hv_go<T, 3>(HV_A); break;
        default: hv_go<T, 4>(HV_A); break;
    }
#undef HV_A
}

template<int T>
void mv_launch(const uint8_t* w, const int8_t* xq, float* y, int n_in, int n_out, int nt, int split, float* part, int* count, cudaStream_t q) {
    if constexpr (supported<T>()) {
        const size_t rb = (size_t) (n_in / Fmt<T>::qk) * Fmt<T>::bytes;
        const dim3 grid((unsigned) ((n_out + GROUP - 1) / GROUP), (unsigned) split);
#define MV_A grid, w, rb, xq, y, n_in, n_out, nt, split, part, count, q
        switch ((nt + 7) / 8) {
            case 1: mma_go<T, 1>(MV_A); break;
            case 2: mma_go<T, 2>(MV_A); break;
            case 3: mma_go<T, 3>(MV_A); break;
            default: mma_go<T, 4>(MV_A); break;
        }
#undef MV_A
    }
}

}  // namespace

extern "C" {

int ns_mg_mv_supported(int type) { return known(type) ? 1 : 0; }

// a test: halves of a matrix's pieces the half products decode differently from nh_blocks' values rounded once
int64_t ns_mg_hv_dec_check(ns_gpu* g, int type, const void* w, int64_t npieces) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    int* bad = nullptr;
    NS_CU(cudaMallocAsync(&bad, sizeof(int), g->q));
    NS_CU(cudaMemsetAsync(bad, 0, sizeof(int), g->q));
    switch (type) {
#define HV_C(T) case T: hdec_check_k<T><<<256, 256, 0, g->q>>>((const uint8_t*) w, npieces, bad); break;
        MG_MV_TYPES(HV_C)
#undef HV_C
        default: break;
    }
    int h = 0;
    NS_CU(cudaMemcpyAsync(&h, bad, sizeof(int), cudaMemcpyDeviceToHost, g->q));
    NS_CU(cudaStreamSynchronize(g->q));
    NS_CU(cudaFreeAsync(bad, g->q));
    return h;
    NS_CATCH
}

// a test: pieces of a matrix (its blocks at w, npieces of 32 values) the products decode differently from nh_blocks
int64_t ns_mg_mv_dec_check(ns_gpu* g, int type, const void* w, int64_t npieces) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    int* bad = nullptr;
    NS_CU(cudaMallocAsync(&bad, sizeof(int), g->q));
    NS_CU(cudaMemsetAsync(bad, 0, sizeof(int), g->q));
    switch (type) {
#define MV_C(T) case T: if constexpr (supported<T>()) dec_check_k<T><<<256, 256, 0, g->q>>>((const uint8_t*) w, npieces, bad); break;
        MG_MV_TYPES(MV_C)
#undef MV_C
        default: break;
    }
    int h = 0;
    NS_CU(cudaMemcpyAsync(&h, bad, sizeof(int), cudaMemcpyDeviceToHost, g->q));
    NS_CU(cudaStreamSynchronize(g->q));
    NS_CU(cudaFreeAsync(bad, g->q));
    return h;
    NS_CATCH
}

int ns_mg_mv_split(int64_t n_in, int64_t n_out) {
    // blocks enough to keep every SM's loads in flight (about 4 a SM of the 48 it was tuned on); the split a function
    // of the matrix's shape alone (never of the rows of a pass)
    const int64_t groups = (n_out + GROUP - 1) / GROUP, steps = n_in / (32 * PIECES);
    int64_t s = 1;
    while (groups * s < 192 && s * 2 <= steps) s *= 2;
#ifdef MV_SPLIT1
    s = 1;
#endif
    return (int) s;
}

int64_t ns_mg_mv_scratch(int64_t n_in, int64_t n_out, int64_t nt) {
    const int s = ns_mg_mv_split(n_in, n_out);
    return s > 1 ? (int64_t) s * nt * n_out : 0;
}

int64_t ns_mg_mv_counts(int64_t n_out) { return (n_out + GROUP - 1) / GROUP; }

size_t ns_mg_mv_xq_bytes(int64_t K, int64_t nt) { return (size_t) (nt * (K + K / 2)); }

int ns_mg_mv_mode(int, int) { return 0; }

int ns_mg_mv_quantize(ns_gpu* g, const float* x, int64_t nt, int64_t K, void* xq) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (K % 256 != 0) return ns_fail("ns_mg_mv_quantize: K a multiple of 256");
    const int64_t np = nt * K / 32;
    if (np > 0) quant_k<<<(unsigned) ((np * 32 + 255) / 256), 256, 0, g->q>>>(x, (int8_t*) xq, K, np);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

size_t ns_mg_hv_xbytes(int64_t K, int64_t nt) { return (size_t) (nt * (K * 2 + 16)); }

int ns_mg_hv_quantize(ns_gpu* g, const float* x, int64_t nt, int64_t K, void* xh) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (K % 256 != 0) return ns_fail("ns_mg_hv_quantize: K a multiple of 256");
    if (nt > 0) xh_k<<<(unsigned) nt, 256, 0, g->q>>>(x, (uint8_t*) xh, K);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_mg_hv(ns_gpu* g, int type, const void* w, const void* xh, float* y, int64_t n_in, int64_t n_out, int64_t nt, float* part, int32_t* count) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (!nsq::fmt_of(type).x || !known_any(type)) return ns_fail("ns_mg_hv: type " + std::to_string(type) + " is not one the products take");
    if (n_in % (32 * PIECES) != 0) return ns_fail("ns_mg_hv: n_in not a multiple of 256");
    if (nt < 1 || nt > MAXT) return ns_fail("ns_mg_hv: 1 to 32 rows");
    if (n_out <= 0) return 0;
    const int split = ns_mg_mv_split(n_in, n_out);
    if (split > 1 && (!part || !count)) return ns_fail("ns_mg_hv: this shape splits K: scratch and counts needed");
    switch (type) {
#define HV_L(T) case T: hv_launch<T>((const uint8_t*) w, (const uint8_t*) xh, y, (int) n_in, (int) n_out, (int) nt, split, part, count, g->q); break;
        MG_MV_TYPES(HV_L)
#undef HV_L
    }
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_mg_mv(ns_gpu* g, int type, const void* w, const void* xq, float* y, int64_t n_in, int64_t n_out, int64_t nt, float* part, int32_t* count) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (!known(type)) return ns_fail("ns_mg_mv: type " + std::to_string(type) + " is not one the products take");
    if (n_in % (32 * PIECES) != 0) return ns_fail("ns_mg_mv: n_in not a multiple of 256");
    if (nt < 1 || nt > MAXT) return ns_fail("ns_mg_mv: 1 to 32 rows");
    if (n_out <= 0) return 0;
    const int split = ns_mg_mv_split(n_in, n_out);
    if (split > 1 && (!part || !count)) return ns_fail("ns_mg_mv: this shape splits K: scratch and counts needed");
    const uint8_t* W = (const uint8_t*) w;
    const int8_t* q = (const int8_t*) xq;
    switch (type) {
#define MV_L(T) case T: mv_launch<T>(W, q, y, (int) n_in, (int) n_out, (int) nt, split, part, count, g->q); break;
        MG_MV_TYPES(MV_L)
#undef MV_L
    }
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

}  // extern "C"
