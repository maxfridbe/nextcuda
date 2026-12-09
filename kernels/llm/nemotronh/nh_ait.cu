// nh_ait.cu: llamAmpere's AI+ weight types, read on the GPU in their own layout - the decode products (a matrix's rows,
// a layer's experts in one launch), the expansion to half and the activations' rotation. Written for nextcuda from the
// format as llamAmpere specifies it (ggml/include/ggml.h, ggml/src/ggml-ai4.h, ggml-ai65nl.h; MIT, the ggml authors).
//
// Every one of these types stores 16 rows together (a slab) and its weights in a rotated basis: along K, each block of
// rb = 256 values (128 when K % 256 != 0) is w' = (1/sqrt(rb)) H D w, H the Walsh-Hadamard matrix and D the signs
// ai4_sign_bits. So W x = W' x' with x' = (1/sqrt(rb)) H D x: the decode products take the activation rotated
// (ns_nh_quantize_for), and the expansion to half turns the weights back (w = D H w' / sqrt(rb)), so a GEMM on the
// expansion needs nothing else. A weight is an integer level times its row's fp16 scale:
//   AITk_U (114 k=5, 116 k=3): units of 16 rows x 128 K = [fp16 d[16]][16 tiles of 16 rows x 8 K, 16k bytes each];
//     a tile is a circular MSB-first bit stream, weight n (row n/8, column n%8) the 16-bit state ending at bit
//     k n + k, level ((bytesum(state * C) + 2) >> 2) - 128 with C 0x87D8D12D (k=3) or 0xAA73876B (k=4, 5).
//   AITk_U2_512 (129 k=3, 130 k=4): blocks of 16 rows x 512 K = [fp16 d[16]][4 units' tiles], the same tiles and
//     levels, one scale a row a block.
//   AI65NL (131): units of 16 rows x 128 K, 1,696 bytes: words[2][13][16] (a row's 64 weights a half as 32 13-bit pair
//     codes) and fp16 d[16] - words first in an even unit, scales first in an odd one; a pair code is two sign bits and
//     an 11-bit index of two magnitudes (MAG45 x MAG45, then 23 pairs with 127).
// All levels fit int8, so the products are the int8 ones (dp4a against the activation's Q8_1) with one scale a block.
#include "ns.h"
#include "ns_internal.hpp"
#include "nh.h"
#include "nh_blocks.cuh"

#include <cuda_fp16.h>
#include <string>

namespace {

using nsq::Q8_1;

constexpr int AIT5_U = 114, AIT3_U = 116, AIT3_U2_512 = 129, AIT4_U2_512 = 130, AI65NL = 131;

// the layout of a type: k bits a weight (0: AI65NL), K a block, bytes a 16-row block, the multiplier
struct Lay { int k, bk, bytes; uint32_t c; };
__host__ __device__ constexpr Lay lay(int t) {
    return t == AIT5_U ? Lay{5, 128, 32 + 16 * 16 * 5, 0xAA73876Bu}
         : t == AIT3_U ? Lay{3, 128, 32 + 16 * 16 * 3, 0x87D8D12Du}
         : t == AIT3_U2_512 ? Lay{3, 512, 32 + 4 * 16 * 16 * 3, 0x87D8D12Du}
         : t == AIT4_U2_512 ? Lay{4, 512, 32 + 4 * 16 * 16 * 4, 0xAA73876Bu}
         : t == AI65NL ? Lay{0, 128, 1696, 0u}
         : Lay{-1, 0, 0, 0u};
}
bool is_ait(int t) { return lay(t).k >= 0; }

__constant__ uint32_t k_sign[8] = {0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu, 0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au};
__device__ const uint8_t k_mag45[48] = {1, 3, 5, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 47,
                                        49, 51, 54, 56, 59, 61, 64, 67, 70, 73, 76, 79, 82, 86, 90, 94, 98, 103, 108, 114, 121, 0, 0, 0};
__device__ const uint8_t k_bonus11[16] = {4, 11, 19, 27, 35, 43, 55, 62, 75, 88, 105, 0, 0, 0, 0, 0};

__device__ __forceinline__ float half_of(const uint8_t* p) { return __half2float(*(const __half*) p); }

__device__ __forceinline__ int trellis_level(uint32_t state, uint32_t c) {
    const uint32_t b = __dp4a(state * c, 0x01010101u, 0u);
    return (int) ((b + 2) >> 2) - 128;
}

// AI65NL's pair code (11 bits) as its two magnitudes, a | b << 8
__device__ __forceinline__ uint32_t ai65_pair(uint32_t u11) {
    if (u11 < 2025u) {
        const uint32_t m1 = u11 / 45u;
        return k_mag45[u11 - m1 * 45u] | ((uint32_t) k_mag45[m1] << 8);
    }
    if (u11 < 2036u) return 127u | ((uint32_t) k_bonus11[u11 - 2025u] << 8);
    if (u11 < 2047u) return k_bonus11[u11 - 2036u] | (127u << 8);
    return 127u | (127u << 8);
}

// 8 weights of row r (0..15) of a 16-row slab, columns kc..kc+7 (kc a multiple of 8): their levels, and the scale.
// `pairs`: AI65NL's 2,048 pair magnitudes in shared memory (null: computed)
template<int T>
__device__ __forceinline__ float decode8(const uint8_t* __restrict__ slab, int r, int kc, int (&q)[8], const uint16_t* pairs = nullptr) {
    constexpr Lay L = lay(T);
    if constexpr (T == AI65NL) {
        const int u = kc >> 7;
        const uint8_t* unit = slab + (size_t) u * L.bytes;
        const float d = half_of(unit + ((u & 1) ? 0 : 1664) + 2 * r);
        const uint32_t* hw = (const uint32_t*) (unit + ((u & 1) ? 32 : 0)) + ((kc & 127) >> 6) * 13 * 16 + r;
        const int bit = ((kc & 63) >> 1) * 13, wi = bit >> 5, sh = bit & 31;
        const uint64_t lo = (uint64_t) hw[wi * 16] | ((uint64_t) hw[(wi + 1) * 16] << 32);
        const uint32_t w2 = wi + 2 <= 12 ? hw[(wi + 2) * 16] : 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int p = sh + 13 * i;
            uint32_t code;
            if (p + 13 <= 64) code = (uint32_t) (lo >> p);
            else if (p >= 64) code = w2 >> (p - 64);
            else code = (uint32_t) (lo >> p) | (w2 << (64 - p));
            code &= 0x1FFFu;
            const uint32_t m = pairs ? pairs[code & 0x7FFu] : ai65_pair(code & 0x7FFu);
            const int a0 = m & 0xFF, a1 = m >> 8;
            q[2 * i] = (code & 0x800u) ? -a0 : a0;
            q[2 * i + 1] = (code & 0x1000u) ? -a1 : a1;
        }
        return d;
    } else {
        constexpr int k = L.k, tb = 16 * k, nw = 4 * k, nb = 128 * k;
        const uint8_t* blk = slab + (size_t) (kc / L.bk) * L.bytes;
        const float d = half_of(blk + 2 * r);
        const int ct = (kc % L.bk) >> 3;  // the tile: 128-K unit, then 8 columns
        const uint32_t* wd = (const uint32_t*) (blk + 32 + ct * tb);
        int s = k * 8 * r + k - 16;  // the bit before weight 8r's state
        if (s < 0) s += nb;
        const int w = s >> 5, sh = s & 31;
        const uint32_t w0 = wd[w], w1 = wd[(w + 1) % nw], w2 = wd[(w + 2) % nw];
        // the stream w0 w1 w2 MSB-first: the 16 bits at p are the top half of (w0:w1) << p, (w1:w2) << p - 32, w2 << p - 64
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int p = sh + k * e;
            const uint32_t top = p < 32 ? __funnelshift_l(w1, w0, p) : p < 64 ? __funnelshift_l(w2, w1, p - 32) : w2 << (p - 64);
            q[e] = trellis_level(top >> 16, L.c);
        }
        return d;
    }
}

__device__ __forceinline__ int pack4(int a, int b, int c, int d) {
    return (a & 0xFF) | ((b & 0xFF) << 8) | ((c & 0xFF) << 16) | ((uint32_t) (d & 0xFF) << 24);
}

__host__ __device__ inline size_t slab_bytes(int t, int64_t n_in) { return (size_t) (n_in / lay(t).bk) * lay(t).bytes; }
// ---- the decode products, a unit (128 columns of a slab's 16 rows) a half-warp: every byte read once, coalesced
//
// AITk: lane i of the half-warp takes tile i (16 rows x 8 columns, one 16k-byte bit stream) whole, walking the stream in
// order - a weight's state is the last one shifted by k with the next k bits, at bit positions known when compiled -
// and each row's 8 levels against the activation's 8 values of those columns. AI65NL: lane i takes row i (its 13 + 13
// words, the 16 rows' words side by side). Then each lane holds row i's sum over the units it took.

// bits [pos, pos + n) of the MSB-first stream in w (n <= 16; pos, n known when compiled)
template<int POS, int N, int NW>
__device__ __forceinline__ uint32_t bits_at(const uint32_t (&w)[NW]) {
    constexpr int i = POS >> 5, off = POS & 31;
    if constexpr (off + N <= 32) return (w[i] >> (32 - off - N)) & ((1u << N) - 1u);
    else return ((w[i] << (off + N - 32)) | (w[i + 1] >> (64 - off - N))) & ((1u << N) - 1u);
}

template<int K, int N, int NW, int E = 0>
__device__ __forceinline__ void tile_step(const uint32_t (&w)[NW], uint32_t c, uint32_t& st, int (&q)[8]) {
    if constexpr (E < 8) {
        st = ((st << K) | bits_at<(8 * N + E) * K, K, NW>(w)) & 0xFFFFu;
        q[E] = trellis_level(st, c);
        tile_step<K, N, NW, E + 1>(w, c, st, q);
    }
}

template<int K, int N, int NW>
__device__ __forceinline__ void tile_rows(const uint32_t (&w)[NW], uint32_t c, uint32_t& st, int (&p)[2]) {
    // weights 8 N .. 8 N + 7 of the tile: row N
    int q[8];
    tile_step<K, N, NW>(w, c, st, q);
    p[0] = pack4(q[0], q[1], q[2], q[3]);
    p[1] = pack4(q[4], q[5], q[6], q[7]);
}

template<int K, int NW, int R = 0>
__device__ __forceinline__ void tile_walk(const uint32_t (&w)[NW], uint32_t c, uint32_t& st, int (&p)[16][2]) {
    if constexpr (R < 16) {
        tile_rows<K, R>(w, c, st, p[R]);
        tile_walk<K, NW, R + 1>(w, c, st, p);
    }
}

// the 16 lanes' 16 values each (row sums of 16 tiles) to one a lane: lane i the sum of row i over the half-warp
__device__ __forceinline__ float rows_to_lanes(float (&a)[16], int l16) {
#pragma unroll
    for (int m = 8; m >= 1; m >>= 1) {
        const bool up = l16 & m;
#pragma unroll
        for (int i = 0; i < m; ++i) {
            const float keep = up ? a[i + m] : a[i], send = up ? a[i] : a[i + m];
            a[i] = keep + __shfl_xor_sync(0xffffffffu, send, m);
        }
    }
    return a[0];
}

// a slab's 16 rows . NC columns of x (x + c * xstride), the units shared by the block's half-warps; y[c * ystride + row]
template<int T, int NC>
__device__ __forceinline__ void slab_mv(const uint8_t* __restrict__ slab, const Q8_1* __restrict__ x, size_t xstride, int n_in, int ncols,
                                        float* __restrict__ y, size_t ystride, int row0) {
    constexpr Lay L = lay(T);
    const int lane = threadIdx.x, l16 = lane & 15;
    const int workers = 2 * blockDim.y, wk = threadIdx.y * 2 + (lane >> 4);
    const int nu = n_in / 128;
    float tot[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) tot[c] = 0.f;
    if constexpr (T == AI65NL) {
        for (int u = wk; u < nu; u += workers) {
            const uint8_t* unit = slab + (size_t) u * L.bytes;
            const float d = half_of(unit + ((u & 1) ? 0 : 1664) + 2 * l16);
            const uint32_t* wd = (const uint32_t*) (unit + ((u & 1) ? 32 : 0)) + l16;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint32_t w[14];
#pragma unroll
                for (int i = 0; i < 13; ++i) w[i] = wd[(h * 13 + i) * 16];
                w[13] = 0;
                int p[16];
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    int q[4];
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int pp = 2 * i + j, bit = pp * 13, wi = bit >> 5, off = bit & 31;
                        const uint32_t code = (off + 13 <= 32 ? (w[wi] >> off) : ((w[wi] >> off) | (w[wi + 1] << (32 - off)))) & 0x1FFFu;
                        const uint32_t m = ai65_pair(code & 0x7FFu);
                        q[2 * j] = (code & 0x800u) ? -(int) (m & 0xFF) : (int) (m & 0xFF);
                        q[2 * j + 1] = (code & 0x1000u) ? -(int) (m >> 8) : (int) (m >> 8);
                    }
                    p[i] = pack4(q[0], q[1], q[2], q[3]);
                }
#pragma unroll
                for (int c = 0; c < NC; ++c)
                    if (c < ncols)
#pragma unroll
                        for (int b = 0; b < 2; ++b) {
                            const Q8_1& xb = x[c * xstride + u * 4 + h * 2 + b];
                            const int* xq = (const int*) xb.qs;
                            int sum = 0;
#pragma unroll
                            for (int i = 0; i < 8; ++i) sum = __dp4a(p[8 * b + i], xq[i], sum);
                            tot[c] += d * __low2float(xb.ds) * (float) sum;
                        }
            }
        }
    } else {
        constexpr int k = L.k, nw = 4 * k;
        float acc[NC][16];
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int r = 0; r < 16; ++r) acc[c][r] = 0.f;
        // unit u's tile (this lane's) and its block's 16 row scales, as 16-byte pieces: the next unit's loaded while this
        // one is decoded
        auto load = [&](int u, uint4 (&t)[k], uint4 (&sc)[2]) {
            const uint8_t* blk = slab + (size_t) (u * 128 / L.bk) * L.bytes;
            const uint4* tp = (const uint4*) (blk + 32 + (u % (L.bk / 128)) * 16 * 16 * k + l16 * 16 * k);
#pragma unroll
            for (int i = 0; i < k; ++i) t[i] = tp[i];
            sc[0] = ((const uint4*) blk)[0];
            sc[1] = ((const uint4*) blk)[1];
        };
        uint4 nt[k], ns[2];
        if (wk < nu) load(wk, nt, ns);
        for (int u = wk; u < nu; u += workers) {
            uint32_t w[nw];
#pragma unroll
            for (int i = 0; i < k; ++i) {
                // MSB-first stream of little-endian words: word j is w[j] as stored
                w[4 * i] = nt[i].x; w[4 * i + 1] = nt[i].y; w[4 * i + 2] = nt[i].z; w[4 * i + 3] = nt[i].w;
            }
            const uint32_t sw[8] = {ns[0].x, ns[0].y, ns[0].z, ns[0].w, ns[1].x, ns[1].y, ns[1].z, ns[1].w};
            if (u + workers < nu) load(u + workers, nt, ns);
            uint32_t st = bits_at<128 * k - (16 - k), 16 - k, nw>(w);
            int p[16][2];
            tile_walk<k, nw>(w, L.c, st, p);
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (c < ncols) {
                    const Q8_1& xb = x[c * xstride + u * 4 + (l16 >> 2)];
                    const int* xw = (const int*) xb.qs + 2 * (l16 & 3);  // Q8_1 is 36 bytes: its values only 4-byte aligned
                    const int2 xq = make_int2(xw[0], xw[1]);
                    const float dx = __low2float(xb.ds);
#pragma unroll
                    for (int r = 0; r < 16; ++r) {
                        const __half2 dd = *(const __half2*) &sw[r >> 1];
                        const float d = (r & 1) ? __high2float(dd) : __low2float(dd);
                        acc[c][r] += d * dx * (float) __dp4a(p[r][1], xq.y, __dp4a(p[r][0], xq.x, 0));
                    }
                }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) tot[c] = rows_to_lanes(acc[c], l16);
    }
    // lane i of each half-warp holds row i's share: the shares through shared memory, added
    __shared__ float red[16][NC][16];
#pragma unroll
    for (int c = 0; c < NC; ++c) red[wk][c][l16] = tot[c];
    __syncthreads();
    const int tid = threadIdx.y * 32 + lane;
    if (tid < NC * 16) {
        const int c = tid / 16, r = tid % 16;
        float v = 0.f;
        for (int i = 0; i < workers; ++i) v += red[i][c][r];
        if (c < ncols) y[c * ystride + row0 + r] = v;
    }
}

// y [c][n_out] = W . x column c (NC at a time): a block a slab
template<int T, int NC>
__global__ void __launch_bounds__(256) ait_mmvq_k(const uint8_t* __restrict__ w, const Q8_1* __restrict__ x, float* __restrict__ y, int n_in, int n_out, int ncols) {
    slab_mv<T, NC>(w + (size_t) blockIdx.x * slab_bytes(T, n_in), x, n_in / 32, n_in, ncols, y, n_out, blockIdx.x * 16);
}

// the experts of a layer: entry e's matrix at wp[e] . Q8_1 row xrow[e]: a block a slab of an entry
template<int T>
__global__ void __launch_bounds__(256) ait_mmvq_ptrs_k(const unsigned long long* __restrict__ wp, const int32_t* __restrict__ xrow, const Q8_1* __restrict__ x,
                                                       float* __restrict__ y, int n_in, int n_out) {
    const int e = blockIdx.y;
    slab_mv<T, 1>((const uint8_t*) wp[e] + (size_t) blockIdx.x * slab_bytes(T, n_in), x + (size_t) xrow[e] * (n_in / 32), 0, n_in, 1, y + (size_t) e * n_out, 0,
                  blockIdx.x * 16);
}

// warps a block: a half-warp two units where there are enough (one in flight while one is decoded), up to 8 warps
inline int warps_for(int64_t n_in) {
    const int64_t units = n_in / 128, w = units >= 8 ? units / 4 : units / 2;
    return (int) (w < 1 ? 1 : w > 8 ? 8 : w);
}

// ---- the routed experts on the int8 tensor cores (AIT3_U), ported from llamAmpere's k_q4f_ai4_moeglu_fast
// (ggml-cuda/ai4-qwen4-moeglu.cu, ai4-kern.cuh; MIT, the ggml authors / llamAmpere). docs/perf-lessons-llamampere.md 1.
//
// A block is one 16-row slab of one expert for up to 8 routes (pairs) that chose that expert: the slab is the M=16 of
// mma.m16n8k32.s8, the routes its N=8 columns. Lane (g = lane / 4, t = lane % 4) decodes rows g and g + 8 of tile
// 4j + t (j = 0..3: a 128-K unit is four MMAs) straight into its A registers; its B registers are the activation's
// int8 at the same columns. Four warps a block, a warp's units (warp, warp + 4, ...) through a two-stage cp.async ring
// (gate and up interleaved). Activations: int8 in the rotated basis, one float scale a 256 (ns_nh_ait_prep).

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const uint32_t d = (uint32_t) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(gmem));
}
__device__ __forceinline__ void cp_async4(void* smem, const void* gmem) {
    const uint32_t d = (uint32_t) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(d), "l"(gmem));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template<int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void mma_s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// four levels from a 32-bit window whose 16-bit states sit at shifts 3k, 2k, k, 0: level = byte 1 of
// dp4a(state * C, 0x40404040, 128 - 32768) = ((bytesum + 2) >> 2) - 128 as an int8, packed by byte permutes
template<int KR>
__device__ __forceinline__ uint32_t levels4(uint32_t f, uint32_t c) {
    constexpr uint32_t B = 128u - 32768u;
    const uint32_t r0 = __dp4a(((f >> (3 * KR)) & 0xFFFFu) * c, 0x40404040u, B), r1 = __dp4a(((f >> (2 * KR)) & 0xFFFFu) * c, 0x40404040u, B);
    const uint32_t r2 = __dp4a(((f >> KR) & 0xFFFFu) * c, 0x40404040u, B), r3 = __dp4a((f & 0xFFFFu) * c, 0x40404040u, B);
    return __byte_perm(__byte_perm(r0, r1, 0x0051), __byte_perm(r2, r3, 0x0051), 0x5410);
}

// the stream words and shift of row R's 8 states in a k = 3 tile (12 words): bits [24 R - 13, 24 R + 19)
struct Win { int w0, w1, sh; };
__device__ __forceinline__ Win k3_win(int R) {
    int s = 24 * R - 13;
    if (s < 0) s += 384;
    return Win{s >> 5, (s >> 5) + 1 == 12 ? 0 : (s >> 5) + 1, s & 31};
}
// row R's 8 levels of a k = 3 tile: lo = columns 0..3, hi = 4..7
__device__ __forceinline__ void levels8_k3(const uint32_t* __restrict__ tile, const Win& w, uint32_t& lo, uint32_t& hi) {
    const uint32_t a = tile[w.w0], b = tile[w.w1];
    const uint32_t top = __funnelshift_l(b, a, w.sh), bot = w.sh == 27 ? b : __funnelshift_l(b, a, w.sh + 5);
    lo = levels4<3>(top >> 7, 0x87D8D12Du);
    hi = levels4<3>(bot, 0x87D8D12Du);
}

constexpr int MMA_WARPS = 4, U3 = 800, CH3 = 768, ST3 = CH3 + 32;  // AIT3_U unit: 32 B scales + 16 tiles x 48 B

// GLU: gate (at wp[r]) and up (at wp[r] + up_off), y = silu(gate) * up; else one matrix at wp[r]. K columns; rows of
// the output M (n_out). Route r's activation row xrow[r] of xq [.][K] (scales xs [.][K/256]); y [r][M].
template<bool GLU, int K>
__global__ void __launch_bounds__(128, 8) ait3_moe_mma_k(const unsigned long long* __restrict__ wp, int64_t up_off, const int32_t* __restrict__ xrow,
                                                         const int8_t* __restrict__ xq, const float* __restrict__ xs, float* __restrict__ y, int M, int routes) {
    constexpr int NMY = K / (128 * MMA_WARPS);  // units a warp
    static_assert(NMY >= 1 && K % (128 * MMA_WARPS) == 0, "K a multiple of 512");
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, slab = blockIdx.x, own = blockIdx.y;
    const unsigned long long me = wp[own];
    // the routes with this expert: this block leads a group of up to 8 of them (the 1st, 9th, ... in route order)
    uint32_t m[2];
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        const int r = w * 32 + lane;
        m[w] = __ballot_sync(0xffffffffu, r < routes && wp[r] == me);
    }
    const int ow = own >> 5;
    const uint32_t omask = (1u << (own & 31)) - 1u;
    const int before = __popc(ow == 0 ? (m[0] & omask) : m[0]) + (ow == 1 ? __popc(m[1] & omask) : 0);
    if (before & 7) return;
    __shared__ int cols[MMA_WARPS][8];
    int N = 0;
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        const uint32_t fw = w < ow ? 0u : w == ow ? (m[w] & ~omask) : m[w];
        if (N < 8 && fw) {
            if ((fw >> lane) & 1u) {
                const int idx = N + __popc(fw & ((1u << lane) - 1u));
                if (idx < 8) cols[warp][idx] = w * 32 + lane;
            }
            N += __popc(fw);
        }
    }
    if (N > 8) N = 8;
    __syncwarp();
    const int g = lane >> 2, t = lane & 3;
    const bool has = g < N;
    const int8_t* xr = xq + (int64_t) (has ? xrow[cols[warp][g]] : 0) * K;
    const int c0 = 2 * t, c1 = 2 * t + 1;
    const float* xs0 = xs + (int64_t) (c0 < N ? xrow[cols[warp][c0]] : 0) * (K / 256);
    const float* xs1 = xs + (int64_t) (c1 < N ? xrow[cols[warp][c1]] : 0) * (K / 256);
    const Win wa = k3_win(g), wb = k3_win(g + 8);

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* ring = smem + warp * 2 * ST3;
    const size_t slab_bytes3 = (size_t) (K / 128) * U3;
    const uint8_t* wg = (const uint8_t*) me + (size_t) slab * slab_bytes3 + (size_t) warp * U3;
    const uint8_t* wu = wg + up_off;
    auto load_unit = [&](const uint8_t* u, int slot) {
        uint8_t* st = ring + slot * ST3;
        // tiles (768 B = 48 x 16) then the 16 fp16 scales (32 B = 2 x 16)
        for (int i = lane; i < ST3 / 16; i += 32) cp_async16(st + i * 16, (i < CH3 / 16 ? u + 32 + i * 16 : u + (i - CH3 / 16) * 16));
    };
    // unit i of this warp: 4 MMAs, its row scales, the routes' activation scales
    auto mma_unit = [&](const uint8_t* st, int i, float (&acc)[4]) {
        const uint32_t* tw = (const uint32_t*) st;
        const __half* sd = (const __half*) (st + CH3);
        const int k0 = (i * MMA_WARPS + warp) * 128;
        int p[4] = {0, 0, 0, 0};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t* tile = tw + (4 * j + t) * 12;
            uint32_t a[4];
            levels8_k3(tile, wa, a[0], a[2]);
            levels8_k3(tile, wb, a[1], a[3]);
            // B: column g's int8 at the tile's 8 columns, K order t*4.. (lo) and 16 + t*4.. (hi) matching A
            uint32_t b0 = 0, b1 = 0;
            if (has) {
                const uint2 v = *(const uint2*) (xr + k0 + (4 * j + t) * 8);
                b0 = v.x;
                b1 = v.y;
            }
            mma_s8(p, a, b0, b1);
        }
        const float d0 = __half2float(sd[g]), d1 = __half2float(sd[g + 8]);
        const float x0 = c0 < N ? xs0[k0 >> 8] : 0.f, x1 = c1 < N ? xs1[k0 >> 8] : 0.f;
        acc[0] += (float) p[0] * d0 * x0;
        acc[1] += (float) p[1] * d0 * x1;
        acc[2] += (float) p[2] * d1 * x0;
        acc[3] += (float) p[3] * d1 * x1;
    };
    float ag[4] = {0.f, 0.f, 0.f, 0.f}, au[4] = {0.f, 0.f, 0.f, 0.f};
    if constexpr (GLU) {
        load_unit(wg, 0);
        cp_commit();
#pragma unroll 1
        for (int i = 0; i < NMY; ++i) {
            load_unit(wu + (size_t) i * MMA_WARPS * U3, 1);
            cp_commit();
            cp_wait<1>();
            __syncwarp();
            mma_unit(ring, i, ag);
            __syncwarp();
            if (i + 1 < NMY) {
                load_unit(wg + (size_t) (i + 1) * MMA_WARPS * U3, 0);
                cp_commit();
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
            __syncwarp();
            mma_unit(ring + ST3, i, au);
            __syncwarp();
        }
    } else {
        load_unit(wg, 0);
        cp_commit();
#pragma unroll 1
        for (int i = 0; i < NMY; ++i) {
            if (i + 1 < NMY) {
                load_unit(wg + (size_t) (i + 1) * MMA_WARPS * U3, (i + 1) & 1);
                cp_commit();
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
            __syncwarp();
            mma_unit(ring + (i & 1) * ST3, i, ag);
            __syncwarp();
        }
    }
    // the warps' partial sums through shared memory (the ring is done with), warp 0 adds and writes
    __syncthreads();
    float* red = (float*) smem;
    constexpr int RS = (MMA_WARPS - 1) * 4 * 32;
    if (warp > 0)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            red[((warp - 1) * 4 + q) * 32 + lane] = ag[q];
            if (GLU) red[RS + ((warp - 1) * 4 + q) * 32 + lane] = au[q];
        }
    __syncthreads();
    if (warp == 0) {
        for (int w = 0; w < MMA_WARPS - 1; ++w)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                ag[q] += red[(w * 4 + q) * 32 + lane];
                if (GLU) au[q] += red[RS + (w * 4 + q) * 32 + lane];
            }
        const int r = slab * 16 + g;
        auto out = [&](float gv, float uv) { return GLU ? uv * (gv / (1.f + __expf(-gv))) : gv; };
        if (c0 < N) {
            y[(int64_t) cols[0][c0] * M + r] = out(ag[0], au[0]);
            y[(int64_t) cols[0][c0] * M + r + 8] = out(ag[2], au[2]);
        }
        if (c1 < N) {
            y[(int64_t) cols[0][c1] * M + r] = out(ag[1], au[1]);
            y[(int64_t) cols[0][c1] * M + r + 8] = out(ag[3], au[3]);
        }
    }
}

// ---- prompt passes: the routed experts as one grouped GEMM over all experts (llamAmpere's ai23_launch_id_gemm idea)
// The routes sorted by expert on the device into tiles of at most GT_BN rows (no host read-back), then one launch a
// matrix: a block per (64 output rows, tile); each warp owns a 16-row slab across all of K and decodes each 128-column
// unit once for up to 8 MMAs of 8 routes (the decode kernel above decodes it for one).
constexpr int GT_BN = 64;

// order [n]: the routes grouped by expert; tiles [max_tiles][2]: (start in order, rows); *ntiles. One block.
__global__ void ait3_tiles_k(const int32_t* __restrict__ ids, int n, int E, int32_t* __restrict__ order, int32_t* __restrict__ tiles,
                             int32_t* __restrict__ ntiles, int max_tiles) {
    extern __shared__ int tsh[];
    int *cnt = tsh, *off = tsh + E, *toff = tsh + 2 * E;
    for (int i = threadIdx.x; i < E; i += blockDim.x) cnt[i] = 0;
    __syncthreads();
    for (int p = threadIdx.x; p < n; p += blockDim.x) atomicAdd(&cnt[ids[p]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int o = 0, to = 0;
        for (int e = 0; e < E; ++e) {
            off[e] = o;
            toff[e] = to;
            o += cnt[e];
            to += (cnt[e] + GT_BN - 1) / GT_BN;
        }
        *ntiles = to < max_tiles ? to : max_tiles;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < E; e += blockDim.x)
        for (int j = 0; j * GT_BN < cnt[e]; ++j) {
            const int t = toff[e] + j;
            if (t < max_tiles) {
                tiles[2 * t] = off[e] + j * GT_BN;
                tiles[2 * t + 1] = min(GT_BN, cnt[e] - j * GT_BN);
            }
        }
    __syncthreads();
    for (int p = threadIdx.x; p < n; p += blockDim.x) order[atomicAdd(&off[ids[p]], 1)] = p;
}

// GLU: gate (wp[p]) and up (wp[p] + up_off) -> y [p][M] = silu(gate) * up; else one matrix -> y [p][M]. Route p's
// activation row: p / kk (kk > 0: the token's row of x) or p (kk = 0: the route's own row). xq/xs from ns_nh_ait_prep.
template<bool GLU, int K>
__global__ void __launch_bounds__(128) ait3_moe_gemm_k(const unsigned long long* __restrict__ wp, int64_t up_off, const int32_t* __restrict__ order,
                                                       const int32_t* __restrict__ tiles, const int32_t* __restrict__ ntiles, int kk,
                                                       const int8_t* __restrict__ xq, const float* __restrict__ xs, float* __restrict__ y, int M) {
    constexpr int NU = K / 128, NB = GLU ? 2 : 1;
    const int tile = blockIdx.y;
    if (tile >= *ntiles) return;
    const int beg = tiles[2 * tile], cnt = tiles[2 * tile + 1];
    __shared__ int pr[GT_BN], xr[GT_BN];
    if (threadIdx.x < GT_BN) {
        const int p = threadIdx.x < cnt ? order[beg + threadIdx.x] : -1;
        pr[threadIdx.x] = p;
        xr[threadIdx.x] = p < 0 ? 0 : (kk > 0 ? p / kk : p);
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, slab = blockIdx.x * 4 + warp;
    if (slab * 16 >= M) return;
    const int g = lane >> 2, t = lane & 3, NT = (cnt + 7) >> 3;
    const uint8_t* wg = (const uint8_t*) wp[pr[0]] + (size_t) slab * NU * U3;
    const Win wa = k3_win(g), wb = k3_win(g + 8);
    extern __shared__ __align__(16) uint8_t gsm[];
    uint8_t* ring = gsm + warp * 2 * NB * ST3;
    auto load_unit = [&](const uint8_t* u, uint8_t* st) {
        for (int i = lane; i < ST3 / 16; i += 32) cp_async16(st + i * 16, (i < CH3 / 16 ? u + 32 + i * 16 : u + (i - CH3 / 16) * 16));
    };
    auto load = [&](int i) {
        uint8_t* st = ring + (i & 1) * NB * ST3;
        load_unit(wg + (size_t) i * U3, st);
        if (GLU) load_unit(wg + up_off + (size_t) i * U3, st + ST3);
        cp_commit();
    };
    auto mma_unit = [&](const uint8_t* st, int i, float (&acc)[8][4]) {
        const uint32_t* tw = (const uint32_t*) st;
        const __half* sd = (const __half*) (st + CH3);
        const int k0 = i * 128;
        uint32_t a[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t* tl = tw + (4 * j + t) * 12;
            levels8_k3(tl, wa, a[j][0], a[j][2]);
            levels8_k3(tl, wb, a[j][1], a[j][3]);
        }
        const float d0 = __half2float(sd[g]), d1 = __half2float(sd[g + 8]);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            if (nt >= NT) break;
            const int8_t* xp = xq + (int64_t) xr[nt * 8 + g] * K + k0 + 8 * t;
            int p4[4] = {0, 0, 0, 0};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint2 v = __ldg((const uint2*) (xp + 32 * j));
                mma_s8(p4, a[j], v.x, v.y);
            }
            const float x0 = __ldg(xs + (int64_t) xr[nt * 8 + 2 * t] * (K / 256) + (k0 >> 8));
            const float x1 = __ldg(xs + (int64_t) xr[nt * 8 + 2 * t + 1] * (K / 256) + (k0 >> 8));
            acc[nt][0] += (float) p4[0] * d0 * x0;
            acc[nt][1] += (float) p4[1] * d0 * x1;
            acc[nt][2] += (float) p4[2] * d1 * x0;
            acc[nt][3] += (float) p4[3] * d1 * x1;
        }
    };
    float ag[8][4], au[GLU ? 8 : 1][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            ag[nt][q] = 0.f;
            if (GLU) au[GLU ? nt : 0][q] = 0.f;
        }
    load(0);
#pragma unroll 1
    for (int i = 0; i < NU; ++i) {
        if (i + 1 < NU) {
            load(i + 1);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncwarp();
        const uint8_t* st = ring + (i & 1) * NB * ST3;
        mma_unit(st, i, ag);
        if constexpr (GLU) mma_unit(st + ST3, i, *reinterpret_cast<float(*)[8][4]>(&au[0][0]));
        __syncwarp();
    }
    const int r = slab * 16 + g;
    auto out = [&](float gv, float uv) { return GLU ? uv * (gv / (1.f + __expf(-gv))) : gv; };
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        if (nt >= NT) break;
        const int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
        const int u = GLU ? nt : 0;
        if (c0 < cnt) {
            y[(int64_t) pr[c0] * M + r] = out(ag[nt][0], GLU ? au[u][0] : 0.f);
            y[(int64_t) pr[c0] * M + r + 8] = out(ag[nt][2], GLU ? au[u][2] : 0.f);
        }
        if (c1 < cnt) {
            y[(int64_t) pr[c1] * M + r] = out(ag[nt][1], GLU ? au[u][1] : 0.f);
            y[(int64_t) pr[c1] * M + r + 8] = out(ag[nt][3], GLU ? au[u][3] : 0.f);
        }
    }
}

// the grouped GEMM, version 2: W warps a block (16 W output rows), each 128-column unit of the tile's activations (64
// rows x 128 int8, rows padded to 144 B against bank conflicts) and their scales staged once in shared memory for all
// the warps (version 1: each warp read them from global memory)
constexpr int GB_ST = 144;
template<bool GLU, int K, int W>
__global__ void __launch_bounds__(W * 32) ait3_moe_gemm2_k(const unsigned long long* __restrict__ wp, int64_t up_off, const int32_t* __restrict__ order,
                                                           const int32_t* __restrict__ tiles, const int32_t* __restrict__ ntiles, int kk,
                                                           const int8_t* __restrict__ xq, const float* __restrict__ xs, float* __restrict__ y, int M) {
    constexpr int NU = K / 128, NB = GLU ? 2 : 1;
    const int tile = blockIdx.y;
    if (tile >= *ntiles) return;
    const int beg = tiles[2 * tile], cnt = tiles[2 * tile + 1];
    __shared__ int pr[GT_BN], xr[GT_BN];
    if (threadIdx.x < GT_BN) {
        const int p = threadIdx.x < cnt ? order[beg + threadIdx.x] : -1;
        pr[threadIdx.x] = p;
        xr[threadIdx.x] = p < 0 ? 0 : (kk > 0 ? p / kk : p);
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, slab = blockIdx.x * W + warp;
    const bool on = slab * 16 < M;   // (a warp past M still helps load and meets the barriers)
    const int g = lane >> 2, t = lane & 3, NT = (cnt + 7) >> 3;
    const uint8_t* wg = (const uint8_t*) wp[pr[0]] + (size_t) (on ? slab : 0) * NU * U3;
    const Win wa = k3_win(g), wb = k3_win(g + 8);
    extern __shared__ __align__(16) uint8_t gsm[];
    // [2 stages]: the warps' weight units, then the activations [64][GB_ST] and their scales [64]
    constexpr int WST = W * NB * ST3, XST = GT_BN * GB_ST, SST = WST + XST + GT_BN * 4;
    auto load = [&](int i) {
        uint8_t* st = gsm + (i & 1) * SST;
        uint8_t* mine = st + warp * NB * ST3;
        const uint8_t* u = wg + (size_t) i * U3;
        for (int c = lane; c < ST3 / 16; c += 32) cp_async16(mine + c * 16, (c < CH3 / 16 ? u + 32 + c * 16 : u + (c - CH3 / 16) * 16));
        if (GLU)
            for (int c = lane; c < ST3 / 16; c += 32)
                cp_async16(mine + ST3 + c * 16, (c < CH3 / 16 ? u + up_off + 32 + c * 16 : u + up_off + (c - CH3 / 16) * 16));
        uint8_t* xd = st + WST;
        for (int c = threadIdx.x; c < GT_BN * 8; c += W * 32) {
            const int r = c >> 3, q = c & 7;
            cp_async16(xd + r * GB_ST + q * 16, xq + (int64_t) xr[r] * K + i * 128 + q * 16);
        }
        if (threadIdx.x < GT_BN) ((float*) (xd + XST))[threadIdx.x] = xs[(int64_t) xr[threadIdx.x] * (K / 256) + (i >> 1)];
        cp_commit();
    };
    auto mma_unit = [&](const uint8_t* stw, const uint8_t* xd, const float* xsd, float (&acc)[8][4]) {
        const uint32_t* tw = (const uint32_t*) stw;
        const __half* sd = (const __half*) (stw + CH3);
        uint32_t a[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t* tl = tw + (4 * j + t) * 12;
            levels8_k3(tl, wa, a[j][0], a[j][2]);
            levels8_k3(tl, wb, a[j][1], a[j][3]);
        }
        const float d0 = __half2float(sd[g]), d1 = __half2float(sd[g + 8]);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            if (nt >= NT) break;
            const uint8_t* xp = xd + (nt * 8 + g) * GB_ST + 8 * t;
            int p4[4] = {0, 0, 0, 0};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint2 v = *(const uint2*) (xp + 32 * j);
                mma_s8(p4, a[j], v.x, v.y);
            }
            const float x0 = xsd[nt * 8 + 2 * t], x1 = xsd[nt * 8 + 2 * t + 1];
            acc[nt][0] += (float) p4[0] * d0 * x0;
            acc[nt][1] += (float) p4[1] * d0 * x1;
            acc[nt][2] += (float) p4[2] * d1 * x0;
            acc[nt][3] += (float) p4[3] * d1 * x1;
        }
    };
    float ag[8][4], au[GLU ? 8 : 1][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            ag[nt][q] = 0.f;
            if (GLU) au[GLU ? nt : 0][q] = 0.f;
        }
    load(0);
#pragma unroll 1
    for (int i = 0; i < NU; ++i) {
        if (i + 1 < NU) {
            load(i + 1);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        const uint8_t* st = gsm + (i & 1) * SST;
        if (on) {
            const uint8_t* stw = st + warp * NB * ST3;
            const float* xsd = (const float*) (st + WST + XST);
            mma_unit(stw, st + WST, xsd, ag);
            if constexpr (GLU) mma_unit(stw + ST3, st + WST, xsd, *reinterpret_cast<float(*)[8][4]>(&au[0][0]));
        }
        __syncthreads();
    }
    if (!on) return;
    const int r = slab * 16 + g;
    auto out = [&](float gv, float uv) { return GLU ? uv * (gv / (1.f + __expf(-gv))) : gv; };
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        if (nt >= NT) break;
        const int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
        const int u = GLU ? nt : 0;
        if (c0 < cnt) {
            y[(int64_t) pr[c0] * M + r] = out(ag[nt][0], GLU ? au[u][0] : 0.f);
            y[(int64_t) pr[c0] * M + r + 8] = out(ag[nt][2], GLU ? au[u][2] : 0.f);
        }
        if (c1 < cnt) {
            y[(int64_t) pr[c1] * M + r] = out(ag[nt][1], GLU ? au[u][1] : 0.f);
            y[(int64_t) pr[c1] * M + r + 8] = out(ag[nt][3], GLU ? au[u][3] : 0.f);
        }
    }
}

// the experts' down product (K = 512) without split-K, llamAmpere's DGROUP_M4 (ai4-exp-dgroup.cu
// exp_turbo_dgroup_nosplit_s8): each warp owns a whole 16-row slab across the 4 units of K, two in flight through its
// cp.async ring, and writes its rows itself - no block reduction, no __syncthreads. ait3_moe_mma_k split K over its
// 4 warps (a unit each: one load, nothing to overlap it with, then a reduction through shared memory). Same grouping:
// a block leads up to 8 routes of one expert (the 1st, 9th, ... in route order).
template<int WARPS>
__global__ void __launch_bounds__(WARPS * 32) ait3_moe_down_ns_k(const unsigned long long* __restrict__ wp, const int32_t* __restrict__ xrow,
                                                                const int8_t* __restrict__ xq, const float* __restrict__ xs, float* __restrict__ y, int M,
                                                                int routes) {
    constexpr int K = 512, NU = K / 128;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, slab = blockIdx.x * WARPS + warp, own = blockIdx.y;
    const unsigned long long me = wp[own];
    uint32_t m[2];
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        const int r = w * 32 + lane;
        m[w] = __ballot_sync(0xffffffffu, r < routes && wp[r] == me);
    }
    const int ow = own >> 5;
    const uint32_t omask = (1u << (own & 31)) - 1u;
    const int before = __popc(ow == 0 ? (m[0] & omask) : m[0]) + (ow == 1 ? __popc(m[1] & omask) : 0);
    if (before & 7) return;
    if (slab * 16 >= M) return;
    __shared__ int cols[WARPS][8];
    int N = 0;
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        const uint32_t fw = w < ow ? 0u : w == ow ? (m[w] & ~omask) : m[w];
        if (N < 8 && fw) {
            if ((fw >> lane) & 1u) {
                const int idx = N + __popc(fw & ((1u << lane) - 1u));
                if (idx < 8) cols[warp][idx] = w * 32 + lane;
            }
            N += __popc(fw);
        }
    }
    if (N > 8) N = 8;
    __syncwarp();
    const int g = lane >> 2, t = lane & 3;
    const bool has = g < N;
    const int8_t* xr = xq + (int64_t) (has ? xrow[cols[warp][g]] : 0) * K;
    const int c0 = 2 * t, c1 = 2 * t + 1;
    const float* xs0 = xs + (int64_t) (c0 < N ? xrow[cols[warp][c0]] : 0) * (K / 256);
    const float* xs1 = xs + (int64_t) (c1 < N ? xrow[cols[warp][c1]] : 0) * (K / 256);
    const Win wa = k3_win(g), wb = k3_win(g + 8);
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* ring = smem + warp * 2 * ST3;
    const uint8_t* wbase = (const uint8_t*) me + (size_t) slab * NU * U3;
    auto load_unit = [&](const uint8_t* u, int slot) {
        uint8_t* st = ring + slot * ST3;
        for (int i = lane; i < ST3 / 16; i += 32) cp_async16(st + i * 16, (i < CH3 / 16 ? u + 32 + i * 16 : u + (i - CH3 / 16) * 16));
    };
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    load_unit(wbase, 0);
    cp_commit();
#pragma unroll
    for (int i = 0; i < NU; ++i) {
        if (i + 1 < NU) {
            load_unit(wbase + (size_t) (i + 1) * U3, (i + 1) & 1);
            cp_commit();
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncwarp();
        const uint8_t* st = ring + (i & 1) * ST3;
        const uint32_t* tw = (const uint32_t*) st;
        const __half* sd = (const __half*) (st + CH3);
        const int k0 = i * 128;
        int p[4] = {0, 0, 0, 0};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t* tile = tw + (4 * j + t) * 12;
            uint32_t a[4];
            levels8_k3(tile, wa, a[0], a[2]);
            levels8_k3(tile, wb, a[1], a[3]);
            uint32_t b0 = 0, b1 = 0;
            if (has) {
                const uint2 v = *(const uint2*) (xr + k0 + (4 * j + t) * 8);
                b0 = v.x;
                b1 = v.y;
            }
            mma_s8(p, a, b0, b1);
        }
        const float d0 = __half2float(sd[g]), d1 = __half2float(sd[g + 8]);
        const float x0 = c0 < N ? xs0[k0 >> 8] : 0.f, x1 = c1 < N ? xs1[k0 >> 8] : 0.f;
        acc[0] += (float) p[0] * d0 * x0;
        acc[1] += (float) p[1] * d0 * x1;
        acc[2] += (float) p[2] * d1 * x0;
        acc[3] += (float) p[3] * d1 * x1;
        __syncwarp();
    }
    const int r = slab * 16 + g;
    if (c0 < N) {
        y[(int64_t) cols[warp][c0] * M + r] = acc[0];
        y[(int64_t) cols[warp][c0] * M + r + 8] = acc[2];
    }
    if (c1 < N) {
        y[(int64_t) cols[warp][c1] * M + r] = acc[1];
        y[(int64_t) cols[warp][c1] * M + r + 8] = acc[3];
    }
}

// ---- dense AIT5_U products of 1..8 rows on the int8 tensor cores, ported from llamAmpere's k_ai5_verify_imma
// (ggml-cuda/ai5-verify-fast.cu, ai4-kern.cuh levels4_k5 / k5_win; MIT). A block is one 16-row slab (mma M), the rows
// of x its N <= 8 columns; each warp takes units warp, warp + W, ... (a unit: 16 x 128, 32 B of row scales then 16 tiles
// of 20 words, 1312 B) through its own two-stage cp.async ring. Lane (g, t) decodes rows g, g + 8 of tiles 4j + t/2
// (columns 4 (t & 1)..) and 4j + 2 + t/2 into its A registers: K order natural, so B is the activations' int8 at
// 32j + 4t and 32j + 16 + 4t: the rows in llamAmpere's fragment byte order (ns_nh_ait_prep_frag), lane t's 32 bytes
// of a unit two 16-byte loads.
constexpr int U5 = 1312, TW5 = 20;
__device__ __forceinline__ uint32_t levels4_k5(uint32_t f) {
    constexpr uint32_t C = 128u - 32768u, MULT = 0xAA73876Bu;
    const uint32_t r0 = __dp4a(((f >> 15) & 0xFFFFu) * MULT, 0x40404040u, C), r1 = __dp4a(((f >> 10) & 0xFFFFu) * MULT, 0x40404040u, C);
    const uint32_t r2 = __dp4a(((f >> 5) & 0xFFFFu) * MULT, 0x40404040u, C), r3 = __dp4a((f & 0xFFFFu) * MULT, 0x40404040u, C);
    return __byte_perm(__byte_perm(r0, r1, 0x0051), __byte_perm(r2, r3, 0x0051), 0x5410);
}
// symbols n0..n0+3 (n0 = 8R + 4h) of a rate-5 tile: stream bits [5 n0 - 12, 5 n0 + 20) mod 640
__device__ __forceinline__ Win k5_win(int R, int h) {
    int s = 40 * R + 20 * h - 12;
    if (s < 0) s += 640;
    return Win{s >> 5, (s >> 5) + 1 == 20 ? 0 : (s >> 5) + 1, s & 31};
}
template<int WARPS>
__global__ void __launch_bounds__(WARPS * 32) ait5_mma_k(const uint8_t* __restrict__ W, const int8_t* __restrict__ xq, const float* __restrict__ xs,
                                                         float* __restrict__ Y, int M, int N, int K) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, slab = blockIdx.x;
    const int nk = K >> 7, xsn = K >> 8;
    const uint8_t* wsl = W + (int64_t) slab * nk * U5;
    const bool has = g < N;
    const int8_t* xr = xq + (int64_t) (has ? g : 0) * K + 32 * t;
    const int c0 = 2 * t, c1 = c0 + 1;
    const float* xs0 = xs + (int64_t) (c0 < N ? c0 : 0) * xsn;
    const float* xs1 = xs + (int64_t) (c1 < N ? c1 : 0) * xsn;
    uint8_t* ring = smem + warp * 2 * U5;
    const Win wa = k5_win(g, t & 1), wb = k5_win(g + 8, t & 1);
    auto load_unit = [&](int u, int st) {
        uint8_t* d = ring + st * U5;
        const uint8_t* src = wsl + (int64_t) u * U5;
        for (int i = lane; i < U5 / 16; i += 32) cp_async16(d + i * 16, src + i * 16);
        cp_commit();
    };
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    int st = 0;
    if (warp < nk) load_unit(warp, 0);
#pragma unroll 1
    for (int u = warp; u < nk; u += WARPS) {
        const int un = u + WARPS;
        if (un < nk) {
            load_unit(un, st ^ 1);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncwarp();
        const uint8_t* us = ring + st * U5;
        const __half* sd = (const __half*) us;
        const uint32_t* tl = (const uint32_t*) (us + 32) + (t >> 1) * TW5;
        int p[4] = {0, 0, 0, 0};
        uint4 xv[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
        if (has) {
            xv[0] = __ldg((const uint4*) (xr + u * 128));
            xv[1] = __ldg((const uint4*) (xr + u * 128) + 1);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t* ta = tl + 4 * j * TW5;
            const uint32_t* tb = ta + 2 * TW5;
            uint32_t a[4];
            a[0] = levels4_k5(__funnelshift_l(ta[wa.w1], ta[wa.w0], wa.sh));
            a[1] = levels4_k5(__funnelshift_l(ta[wb.w1], ta[wb.w0], wb.sh));
            a[2] = levels4_k5(__funnelshift_l(tb[wa.w1], tb[wa.w0], wa.sh));
            a[3] = levels4_k5(__funnelshift_l(tb[wb.w1], tb[wb.w0], wb.sh));
            const uint4& x = xv[j >> 1];
            mma_s8(p, a, (j & 1) ? x.z : x.x, (j & 1) ? x.w : x.y);
        }
        const float d0 = __half2float(sd[g]), d1 = __half2float(sd[g + 8]);
        const float x0 = c0 < N ? __ldg(xs0 + (u >> 1)) : 0.f, x1 = c1 < N ? __ldg(xs1 + (u >> 1)) : 0.f;
        acc[0] += (float) p[0] * d0 * x0;
        acc[1] += (float) p[1] * d0 * x1;
        acc[2] += (float) p[2] * d1 * x0;
        acc[3] += (float) p[3] * d1 * x1;
        __syncwarp();
        st ^= 1;
    }
    __syncthreads();
    float* red = (float*) smem;
    if (warp > 0)
#pragma unroll
        for (int q = 0; q < 4; ++q) red[((warp - 1) * 4 + q) * 32 + lane] = acc[q];
    __syncthreads();
    if (warp == 0) {
        for (int w = 0; w < WARPS - 1; ++w)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[q] += red[(w * 4 + q) * 32 + lane];
        const int r0 = slab * 16 + g;
        if (c0 < N) {
            Y[(int64_t) c0 * M + r0] = acc[0];
            Y[(int64_t) c0 * M + r0 + 8] = acc[2];
        }
        if (c1 < N) {
            Y[(int64_t) c1 * M + r0] = acc[1];
            Y[(int64_t) c1 * M + r0 + 8] = acc[3];
        }
    }
}

// ---- dense AITk_U2_512 products (129 k=3, 130 k=4) of 1..8 rows on the int8 tensor cores: ait5_mma_k's scheme for
// the 512-column blocks (32 B of row scales, then 4 units of 16 tiles of 4k words). A lane's 4 symbols n0 = 8 R + 4 h
// of a tile are the 32-bit window ending at bit k n0 + 4 k (states at shifts 3k, 2k, k, 0: levels4<k>), as k5_win
// for k = 5. Stage = the block's scales + one unit's tiles.
template<int KB>
__device__ __forceinline__ Win ku2_win(int R, int h) {
    constexpr int TB = 128 * KB;
    int s = KB * (8 * R + 4 * h) + 4 * KB - 32;
    if (s < 0) s += TB;
    return Win{s >> 5, (s >> 5) + 1 == 4 * KB ? 0 : (s >> 5) + 1, s & 31};
}
template<int KB, int WARPS>
__global__ void __launch_bounds__(WARPS * 32) aitu2_mma_k(const uint8_t* __restrict__ W, const int8_t* __restrict__ xq, const float* __restrict__ xs,
                                                          float* __restrict__ Y, int M, int N, int K) {
    constexpr int TW = 4 * KB, UT = 16 * TW * 4, BB = 32 + 4 * UT, ST = 32 + UT;
    constexpr uint32_t CM = KB == 3 ? 0x87D8D12Du : 0xAA73876Bu;
    extern __shared__ __align__(16) uint8_t smem[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, slab = blockIdx.x;
    const int nk = K >> 7, xsn = K >> 8;
    const uint8_t* wsl = W + (int64_t) slab * (nk / 4) * BB;
    const bool has = g < N;
    const int8_t* xr = xq + (int64_t) (has ? g : 0) * K + 32 * t;
    const int c0 = 2 * t, c1 = c0 + 1;
    const float* xs0 = xs + (int64_t) (c0 < N ? c0 : 0) * xsn;
    const float* xs1 = xs + (int64_t) (c1 < N ? c1 : 0) * xsn;
    uint8_t* ring = smem + warp * 2 * ST;
    const Win wa = ku2_win<KB>(g, t & 1), wb = ku2_win<KB>(g + 8, t & 1);
    auto load_unit = [&](int u, int st) {
        uint8_t* d = ring + st * ST;
        const uint8_t* blk = wsl + (int64_t) (u >> 2) * BB;
        const uint8_t* tiles = blk + 32 + (u & 3) * UT;
        for (int i = lane; i < ST / 16; i += 32) cp_async16(d + i * 16, i < 2 ? blk + i * 16 : tiles + (i - 2) * 16);
        cp_commit();
    };
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    int st = 0;
    if (warp < nk) load_unit(warp, 0);
#pragma unroll 1
    for (int u = warp; u < nk; u += WARPS) {
        const int un = u + WARPS;
        if (un < nk) {
            load_unit(un, st ^ 1);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncwarp();
        const uint8_t* us = ring + st * ST;
        const __half* sd = (const __half*) us;
        const uint32_t* tl = (const uint32_t*) (us + 32) + (t >> 1) * TW;
        int p[4] = {0, 0, 0, 0};
        uint4 xv[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
        if (has) {
            xv[0] = __ldg((const uint4*) (xr + u * 128));
            xv[1] = __ldg((const uint4*) (xr + u * 128) + 1);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t* ta = tl + 4 * j * TW;
            const uint32_t* tb = ta + 2 * TW;
            uint32_t a[4];
            a[0] = levels4<KB>(__funnelshift_l(ta[wa.w1], ta[wa.w0], wa.sh), CM);
            a[1] = levels4<KB>(__funnelshift_l(ta[wb.w1], ta[wb.w0], wb.sh), CM);
            a[2] = levels4<KB>(__funnelshift_l(tb[wa.w1], tb[wa.w0], wa.sh), CM);
            a[3] = levels4<KB>(__funnelshift_l(tb[wb.w1], tb[wb.w0], wb.sh), CM);
            const uint4& x = xv[j >> 1];
            mma_s8(p, a, (j & 1) ? x.z : x.x, (j & 1) ? x.w : x.y);
        }
        const float d0 = __half2float(sd[g]), d1 = __half2float(sd[g + 8]);
        const float x0 = c0 < N ? __ldg(xs0 + (u >> 1)) : 0.f, x1 = c1 < N ? __ldg(xs1 + (u >> 1)) : 0.f;
        acc[0] += (float) p[0] * d0 * x0;
        acc[1] += (float) p[1] * d0 * x1;
        acc[2] += (float) p[2] * d1 * x0;
        acc[3] += (float) p[3] * d1 * x1;
        __syncwarp();
        st ^= 1;
    }
    __syncthreads();
    float* red = (float*) smem;
    if (warp > 0)
#pragma unroll
        for (int q = 0; q < 4; ++q) red[((warp - 1) * 4 + q) * 32 + lane] = acc[q];
    __syncthreads();
    if (warp == 0) {
        for (int w = 0; w < WARPS - 1; ++w)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[q] += red[(w * 4 + q) * 32 + lane];
        const int r0 = slab * 16 + g;
        if (c0 < N) {
            Y[(int64_t) c0 * M + r0] = acc[0];
            Y[(int64_t) c0 * M + r0 + 8] = acc[2];
        }
        if (c1 < N) {
            Y[(int64_t) c1 * M + r0] = acc[1];
            Y[(int64_t) c1 * M + r0 + 8] = acc[3];
        }
    }
}

// ---- dense AI65NL products of 1..8 rows on the int8 tensor cores, ported from llamAmpere's k_ai65nl_verify_imma
// (ggml-cuda/ai65-verify-fast.cu; MIT). A unit is 16 rows x 128: two halves of 64 columns, each 13 words a row (32 pair
// codes of 13 bits: an 11-bit index into the 2,048 magnitude pairs, two signs), words row-interleaved; the 16 fp16 row
// scales after the words in an even unit, before them in an odd one (1,696 B). A block a 16-row slab, the 2,048 pairs in
// shared memory (4 KB), each warp's units through a two-stage cp.async ring; B in fragment byte order, a scale a 256.
constexpr int U65 = 1696;
__device__ uint16_t g_ai65_lut[2048];
__global__ void ai65_lut_k() {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 2048) g_ai65_lut[i] = (uint16_t) ai65_pair((uint32_t) i);
}
__device__ __forceinline__ uint32_t ai65_sign4(uint32_t p0123, uint32_t bits26) {
    const uint32_t s4 = ((bits26 >> 11) & 0x3u) | ((bits26 >> 22) & 0xCu);
    const uint32_t add4 = (s4 * 0x00204081u) & 0x01010101u;
    return (p0123 ^ (add4 * 255u)) + add4;
}
struct JOffs { int i0, i1, bo0, i2, i3, bo2; };
__device__ __forceinline__ JOffs ai65_joffs(int jh, int g, int t) {
    const int p0 = jh * 16 + 2 * t, p2 = p0 + 8;
    const int b0 = p0 * 13, w0 = b0 >> 5, w1 = w0 < 12 ? w0 + 1 : 12;
    const int b2 = p2 * 13, w2 = b2 >> 5, w3 = w2 < 12 ? w2 + 1 : 12;
    return {w0 * 16 + g, w1 * 16 + g, b0 & 31, w2 * 16 + g, w3 * 16 + g, b2 & 31};
}
__device__ __forceinline__ uint32_t ai65_2pairs(const uint32_t* __restrict__ sw, const uint16_t* __restrict__ lut, int i0, int i1, int bo) {
    const uint32_t bits26 = __funnelshift_r(sw[i0], sw[i1], bo);
    const uint32_t p01 = lut[bits26 & 0x7FFu], p23 = lut[(bits26 >> 13) & 0x7FFu];
    return ai65_sign4(__byte_perm(p01, p23, 0x5410u), bits26);
}
__device__ __forceinline__ void ai65_afrag(const uint32_t* __restrict__ sw, const uint16_t* __restrict__ lut, const JOffs& jo, uint32_t (&a)[4]) {
    a[0] = ai65_2pairs(sw, lut, jo.i0, jo.i1, jo.bo0);
    a[1] = ai65_2pairs(sw, lut, jo.i0 + 8, jo.i1 + 8, jo.bo0);
    a[2] = ai65_2pairs(sw, lut, jo.i2, jo.i3, jo.bo2);
    a[3] = ai65_2pairs(sw, lut, jo.i2 + 8, jo.i3 + 8, jo.bo2);
}
template<int WARPS>
__global__ void __launch_bounds__(WARPS * 32) ai65_mma_k(const uint8_t* __restrict__ W, const int8_t* __restrict__ xq, const float* __restrict__ xs,
                                                         float* __restrict__ Y, int M, int N, int K) {
    extern __shared__ __align__(16) uint8_t smem[];
    uint16_t* lut = (uint16_t*) smem;
    uint8_t* rings = smem + 4096;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, slab = blockIdx.x;
    for (int i = tid; i < 256; i += WARPS * 32) ((uint4*) lut)[i] = ((const uint4*) g_ai65_lut)[i];
    __syncthreads();
    const int nk = K >> 7, xsn = K >> 8;
    const uint8_t* wsl = W + (int64_t) slab * nk * U65;
    const bool has = g < N;
    const int8_t* xr = xq + (int64_t) (has ? g : 0) * K + 32 * t;
    const int c0 = 2 * t, c1 = c0 + 1;
    const float* xs0 = xs + (int64_t) (c0 < N ? c0 : 0) * xsn;
    const float* xs1 = xs + (int64_t) (c1 < N ? c1 : 0) * xsn;
    const JOffs jo0 = ai65_joffs(0, g, t), jo1 = ai65_joffs(1, g, t);
    uint8_t* ring = rings + warp * 2 * U65;
    auto load_unit = [&](int u, int st) {
        uint8_t* d = ring + st * U65;
        const uint8_t* src = wsl + (int64_t) u * U65;
        for (int i = lane; i < U65 / 16; i += 32) cp_async16(d + i * 16, src + i * 16);
        cp_commit();
    };
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    int st = 0;
    if (warp < nk) load_unit(warp, 0);
#pragma unroll 1
    for (int u = warp; u < nk; u += WARPS) {
        const int un = u + WARPS;
        if (un < nk) {
            load_unit(un, st ^ 1);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncwarp();
        const uint8_t* us = ring + st * U65;
        const int odd = u & 1;
        const __half* sd = (const __half*) (us + (odd ? 0 : 1664));
        const uint32_t* h0 = (const uint32_t*) (us + (odd ? 32 : 0));
        const uint32_t* h1 = h0 + 13 * 16;
        uint4 x0 = make_uint4(0, 0, 0, 0), x1 = make_uint4(0, 0, 0, 0);
        if (has) {
            x0 = __ldg((const uint4*) (xr + u * 128));
            x1 = __ldg((const uint4*) (xr + u * 128) + 1);
        }
        int p[4] = {0, 0, 0, 0};
        uint32_t a[4];
        ai65_afrag(h0, lut, jo0, a);
        mma_s8(p, a, x0.x, x0.y);
        ai65_afrag(h0, lut, jo1, a);
        mma_s8(p, a, x0.z, x0.w);
        ai65_afrag(h1, lut, jo0, a);
        mma_s8(p, a, x1.x, x1.y);
        ai65_afrag(h1, lut, jo1, a);
        mma_s8(p, a, x1.z, x1.w);
        const float d0 = __half2float(sd[g]), d1 = __half2float(sd[g + 8]);
        const float dx0 = c0 < N ? __ldg(xs0 + (u >> 1)) : 0.f, dx1 = c1 < N ? __ldg(xs1 + (u >> 1)) : 0.f;
        acc[0] += (float) p[0] * d0 * dx0;
        acc[1] += (float) p[1] * d0 * dx1;
        acc[2] += (float) p[2] * d1 * dx0;
        acc[3] += (float) p[3] * d1 * dx1;
        __syncwarp();
        st ^= 1;
    }
    __syncthreads();
    float* red = (float*) rings;
    if (warp > 0)
#pragma unroll
        for (int q = 0; q < 4; ++q) red[((warp - 1) * 4 + q) * 32 + lane] = acc[q];
    __syncthreads();
    if (warp == 0) {
        for (int w = 0; w < WARPS - 1; ++w)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[q] += red[(w * 4 + q) * 32 + lane];
        const int r0 = slab * 16 + g;
        if (c0 < N) {
            Y[(int64_t) c0 * M + r0] = acc[0];
            Y[(int64_t) c0 * M + r0 + 8] = acc[2];
        }
        if (c1 < N) {
            Y[(int64_t) c1 * M + r0] = acc[1];
            Y[(int64_t) c1 * M + r0 + 8] = acc[3];
        }
    }
}

// rows x [T][C] rotated (x' = H D x / 16 a 256) to int8 with one scale a 256: a warp a 256
template<bool FRAG = false>
__global__ void ait_prep_k(const float* __restrict__ x, int8_t* __restrict__ q, float* __restrict__ sc, int64_t n256);

__device__ __forceinline__ bool sign_neg(int i) { return (k_sign[i >> 5] >> (i & 31)) & 1u; }

// the Walsh-Hadamard transform of 32 lanes x 8 values (index lane * 8 + e) over blocks of `rb` (256 or 128)
__device__ __forceinline__ void fwht(float (&v)[8], int lane, int rb) {
#pragma unroll
    for (int h = 1; h < 8; h <<= 1)
#pragma unroll
        for (int e = 0; e < 8; ++e)
            if (!(e & h)) {
                const float a = v[e], b = v[e + h];
                v[e] = a + b;
                v[e + h] = a - b;
            }
    for (int m = 1; m < rb / 8; m <<= 1)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float o = __shfl_xor_sync(0xffffffffu, v[e], m);
            v[e] = (lane & m) ? o - v[e] : v[e] + o;
        }
}

// W [rows][K] to half or float32 in the model's basis: a warp 256 columns of a row (8 a lane), decoded, transformed back
template<int T, typename D>
__global__ void ait_expand_k(const uint8_t* __restrict__ src, int64_t rows, int K, D* __restrict__ dst) {
    const int64_t wid = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int per = K / 256;
    if (wid >= rows * per) return;
    const int64_t row = wid / per;
    const int k0 = (int) (wid % per) * 256 + lane * 8;
    int q[8];
    const float d = decode8<T>(src + (size_t) (row >> 4) * slab_bytes(T, K), (int) (row & 15), k0, q);
    float v[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = d * (float) q[e];
    const int rb = K % 256 == 0 ? 256 : 128;
    fwht(v, lane, rb);
    const float s = rb == 256 ? 1.f / 16.f : 0.08838834764831845f;
    const int i0 = (lane * 8) % rb;
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] *= sign_neg(i0 + e) ? -s : s;
    if constexpr (sizeof(D) == 2) {
        __half2 o[4];
#pragma unroll
        for (int e = 0; e < 8; e += 2) o[e / 2] = __floats2half2_rn(v[e], v[e + 1]);
        *(uint4*) (dst + row * K + k0) = *(const uint4*) o;
    } else {
        float4* o = (float4*) (dst + row * K + k0);
        o[0] = make_float4(v[0], v[1], v[2], v[3]);
        o[1] = make_float4(v[4], v[5], v[6], v[7]);
    }
}

// rows x [T][C] rotated (x' = H D x / sqrt(rb)) and made Q8_1: a warp 256 values (8 a lane, a Q8_1 block 4 lanes)
__global__ void rot_q8_1_k(const float* __restrict__ x, Q8_1* __restrict__ y, int64_t n256, int C) {
    const int64_t wid = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= n256) return;
    const int rb = C % 256 == 0 ? 256 : 128;
    const int i0 = (lane * 8) % rb;
    const float4* p = (const float4*) (x + wid * 256 + lane * 8);
    const float4 a = p[0], b = p[1];
    float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int e = 0; e < 8; ++e)
        if (sign_neg(i0 + e)) v[e] = -v[e];
    fwht(v, lane, rb);
    const float s = rb == 256 ? 1.f / 16.f : 0.08838834764831845f;
    float amax = 0.f, sum = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        v[e] *= s;
        amax = fmaxf(amax, fabsf(v[e]));
        sum += v[e];
    }
    for (int o = 1; o < 4; o <<= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = amax / 127.f;
    Q8_1& out = y[wid * 8 + lane / 4];
    int8_t* qs = out.qs + (lane & 3) * 8;
#pragma unroll
    for (int e = 0; e < 8; ++e) qs[e] = (int8_t) (amax == 0.f ? 0 : (int) roundf(v[e] / d));
    if ((lane & 3) == 0) out.ds = __floats2half2_rn(d, sum);
}

template<bool FRAG>
__global__ void ait_prep_k(const float* __restrict__ x, int8_t* __restrict__ q, float* __restrict__ sc, int64_t n256) {
    const int64_t wid = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= n256) return;
    const float4* p = (const float4*) (x + wid * 256 + lane * 8);
    const float4 a = p[0], b = p[1];
    float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int e = 0; e < 8; ++e)
        if (sign_neg(lane * 8 + e)) v[e] = -v[e];
    fwht(v, lane, 256);
    float amax = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        v[e] *= 1.f / 16.f;
        amax = fmaxf(amax, fabsf(v[e]));
    }
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax / 127.f, inv = amax > 0.f ? 127.f / amax : 0.f;
    uint32_t w0 = 0, w1 = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        w0 |= (uint32_t) (uint8_t) (int8_t) __float2int_rn(v[e] * inv) << (8 * e);
        w1 |= (uint32_t) (uint8_t) (int8_t) __float2int_rn(v[4 + e] * inv) << (8 * e);
    }
    if (FRAG) {
        // llamAmpere's fragment byte order (rq4::quantize_act_regs): element lane * 8 + e of the 256 at byte
        // c * 128 + t * 32 + j * 8 + h * 4 + b (c = lane / 16, j = lane % 16 / 4, h = lane % 4 / 2, t = 2 (lane & 1) + e / 4,
        // b = e % 4): lane t of an MMA reads its B registers as one 16-byte load a 64 columns
        int8_t* qr = q + wid * 256 + (lane >> 4) * 128 + ((lane & 15) >> 2) * 8 + ((lane & 3) >> 1) * 4;
        const int t0 = (lane & 1) * 2;
        *(uint32_t*) (qr + t0 * 32) = w0;
        *(uint32_t*) (qr + (t0 + 1) * 32) = w1;
    } else {
        *(uint2*) (q + wid * 256 + lane * 8) = make_uint2(w0, w1);
    }
    if (lane == 0) sc[wid] = d;
}

unsigned blocks_of(int64_t n, int per) { return (unsigned) ((n + per - 1) / per); }

template<typename D>
int expand_2d(ns_gpu* g, int type, const void* src, int64_t rows, int64_t K, D* dst) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (K % lay(type).bk != 0 || K % 256 != 0 || rows % 16 != 0 || ((uintptr_t) dst & 15) != 0) return ns_fail("ns_nh_dequant_2d: type " + std::to_string(type) + " shape or alignment");
    if (rows <= 0) return 0;
    const int64_t warps = rows * (K / 256);
    switch (type) {
#define AIT_EX(T) case T: ait_expand_k<T, D><<<blocks_of(warps * 32, 256), 256, 0, g->q>>>((const uint8_t*) src, rows, (int) K, dst); break;
        AIT_EX(AIT5_U) AIT_EX(AIT3_U) AIT_EX(AIT3_U2_512) AIT_EX(AIT4_U2_512) AIT_EX(AI65NL)
#undef AIT_EX
    }
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

}  // namespace

extern "C" int ns_nh_dequant_f16(ns_gpu* g, int type, const void* src, int64_t n, void* dst);

extern "C" {

int ns_nh_ait_type(int type) { return is_ait(type) ? 1 : 0; }

size_t ns_nh_ait_row_bytes(int type, int64_t n) {
    // a row's share of its slab (whole tensors only: rows come 16 at a time)
    return is_ait(type) && n % lay(type).bk == 0 ? slab_bytes(type, n) / 16 : 0;
}

int ns_nh_ait_mmvq(ns_gpu* g, int type, const void* w, const void* xq, float* y, int64_t n_in, int64_t n_out, int64_t ncols) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (!is_ait(type) || n_in % lay(type).bk != 0 || n_in % 256 != 0 || n_out % 16 != 0) return ns_fail("ns_nh_ait_mmvq: type " + std::to_string(type) + " or its shape");
    if (ncols <= 0 || n_out <= 0) return 0;
    const dim3 grid(blocks_of(n_out, 16)), block(32, warps_for(n_in));
    // up to 4 columns a pass over the weights (a verify pass of 3 drafts reads them once, not twice)
    for (int64_t c0 = 0; c0 < ncols; c0 += 4) {
        const Q8_1* X = (const Q8_1*) xq + c0 * (n_in / 32);
        const int nc = (int) (ncols - c0 < 4 ? ncols - c0 : 4);
        switch (type) {
#define AIT_MV(T) case T: if (nc == 1) ait_mmvq_k<T, 1><<<grid, block, 0, g->q>>>((const uint8_t*) w, X, y + c0 * n_out, (int) n_in, (int) n_out, 1); \
                          else if (nc == 2) ait_mmvq_k<T, 2><<<grid, block, 0, g->q>>>((const uint8_t*) w, X, y + c0 * n_out, (int) n_in, (int) n_out, 2); \
                          else ait_mmvq_k<T, 4><<<grid, block, 0, g->q>>>((const uint8_t*) w, X, y + c0 * n_out, (int) n_in, (int) n_out, nc); break;
            AIT_MV(AIT5_U) AIT_MV(AIT3_U) AIT_MV(AIT3_U2_512) AIT_MV(AIT4_U2_512) AIT_MV(AI65NL)
#undef AIT_MV
        }
    }
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_nh_ait_mmvq_ptrs(ns_gpu* g, int type, const void* wptrs, const int32_t* xrow, const void* xq, float* y, int64_t n_in, int64_t n_out, int64_t n_entries) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (!is_ait(type) || n_in % lay(type).bk != 0 || n_in % 256 != 0 || n_out % 16 != 0) return ns_fail("ns_nh_ait_mmvq_ptrs: type " + std::to_string(type) + " or its shape");
    if (n_entries <= 0) return 0;
    const dim3 grid(blocks_of(n_out, 16), (unsigned) n_entries), block(32, warps_for(n_in));
    switch (type) {
#define AIT_PT(T) case T: ait_mmvq_ptrs_k<T><<<grid, block, 0, g->q>>>((const unsigned long long*) wptrs, xrow, (const Q8_1*) xq, y, (int) n_in, (int) n_out); break;
        AIT_PT(AIT5_U) AIT_PT(AIT3_U) AIT_PT(AIT3_U2_512) AIT_PT(AIT4_U2_512) AIT_PT(AI65NL)
#undef AIT_PT
    }
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_nh_dequant_f16_2d(ns_gpu* g, int type, const void* src, int64_t rows, int64_t K, void* dst) {
    return is_ait(type) ? expand_2d(g, type, src, rows, K, (__half*) dst) : ns_nh_dequant_f16(g, type, src, rows * K, dst);
}

int ns_nh_dequant_f32_2d(ns_gpu* g, int type, const void* src, int64_t rows, int64_t K, float* dst) {
    return is_ait(type) ? expand_2d(g, type, src, rows, K, dst) : ns_nh_dequant_f32(g, type, src, rows * K, dst);
}

int ns_nh_quantize_for(ns_gpu* g, int type, const float* x, int64_t T, int64_t C, void* out) {
    if (!is_ait(type)) return ns_nh_quantize(g, x, T, C, out);
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (C % 256 != 0) return ns_fail("ns_nh_quantize_for: the columns a multiple of 256 for an AI+ type");
    const int64_t n256 = T * C / 256;
    if (n256 > 0) rot_q8_1_k<<<blocks_of(n256 * 32, 256), 256, 0, g->q>>>(x, (Q8_1*) out, n256, (int) C);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

// x [T][C] (C a multiple of 256) to the tensor-core experts' activations: int8 [T][C] and float scales [T][C/256]
size_t ns_nh_ait_prep_bytes(int64_t C, int64_t T) { return (size_t) (T * C) + (size_t) (T * (C / 256)) * 4 + 16; }
// as ns_nh_ait_prep, the int8 in llamAmpere's fragment byte order (the dense tensor-core products' B)
int ns_nh_ait_prep_frag(ns_gpu* g, const float* x, int64_t T, int64_t C, void* out) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (C % 256 != 0) return ns_fail("ns_nh_ait_prep_frag: the columns a multiple of 256");
    const int64_t n256 = T * C / 256;
    float* sc = (float*) (((uintptr_t) out + (size_t) (T * C) + 15) & ~(uintptr_t) 15);
    if (n256 > 0) ait_prep_k<true><<<blocks_of(n256 * 32, 256), 256, 0, g->q>>>(x, (int8_t*) out, sc, n256);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_nh_ait_prep(ns_gpu* g, const float* x, int64_t T, int64_t C, void* out) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (C % 256 != 0) return ns_fail("ns_nh_ait_prep: the columns a multiple of 256");
    const int64_t n256 = T * C / 256;
    int8_t* q = (int8_t*) out;
    float* sc = (float*) (((uintptr_t) out + (size_t) (T * C) + 15) & ~(uintptr_t) 15);
    if (n256 > 0) ait_prep_k<<<blocks_of(n256 * 32, 256), 256, 0, g->q>>>(x, q, sc, n256);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

// the routed experts of a layer (AIT3_U) on the tensor cores: routes r < n (at most 64): GLU (gate at wp[r], up at
// wp[r] + up_off, K = n_in) -> y [n][n_out] = silu(gate) * up, or one matrix. xp from ns_nh_ait_prep of the rows xrow
// indexes. 0 when taken; 1 when the shape is not one these kernels take (the caller uses the products above).
int ns_nh_ait_moe(ns_gpu* g, int type, int glu, const void* wptrs, int64_t up_off, const int32_t* xrow, const void* xp, int64_t x_rows, float* y,
                  int64_t n_in, int64_t n_out, int64_t n) {
    if (type != AIT3_U || n > 64 || n_out % 16 != 0 || (n_in != 2048 && n_in != 512)) return 1;
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (n <= 0) return 0;
    const int8_t* q = (const int8_t*) xp;
    const float* sc = (const float*) (((uintptr_t) xp + (size_t) (x_rows * n_in) + 15) & ~(uintptr_t) 15);
    const dim3 grid((unsigned) (n_out / 16), (unsigned) n), block(128);
    constexpr int smem = MMA_WARPS * 2 * ST3;  // 6,400 B; the reduction (2 x 3 x 4 x 32 floats = 3,072 B) fits
    const auto* wp = (const unsigned long long*) wptrs;
    if (glu && n_in == 2048) ait3_moe_mma_k<true, 2048><<<grid, block, smem, g->q>>>(wp, up_off, xrow, q, sc, y, (int) n_out, (int) n);
    else if (!glu && n_in == 2048) ait3_moe_mma_k<false, 2048><<<grid, block, smem, g->q>>>(wp, 0, xrow, q, sc, y, (int) n_out, (int) n);
    else if (glu) ait3_moe_mma_k<true, 512><<<grid, block, smem, g->q>>>(wp, up_off, xrow, q, sc, y, (int) n_out, (int) n);
    else {
        // verify passes (more than one row's 8 routes): no split-K (at one row the split kernel's 4x the blocks win);
        // NS_AIT_DOWN_NS=0: always the split-K kernel, 4: 4 warps a block (default 2: more blocks, measured better:
        // 32 routes 58.9 split-K, 51.5 four warps, 47.5 us two)
        static const int ns_mode = getenv("NS_AIT_DOWN_NS") ? atoi(getenv("NS_AIT_DOWN_NS")) : 2;
        if (ns_mode != 0 && ns_mode != 4 && n > 8 && n_out % 32 == 0)
            ait3_moe_down_ns_k<2><<<dim3((unsigned) (n_out / 32), (unsigned) n), dim3(64), 2 * 2 * ST3, g->q>>>(wp, xrow, q, sc, y, (int) n_out, (int) n);
        else if (ns_mode != 0 && n > 8 && n_out % 64 == 0)
            ait3_moe_down_ns_k<4><<<dim3((unsigned) (n_out / 64), (unsigned) n), block, smem, g->q>>>(wp, xrow, q, sc, y, (int) n_out, (int) n);
        else
            ait3_moe_mma_k<false, 512><<<grid, block, smem, g->q>>>(wp, 0, xrow, q, sc, y, (int) n_out, (int) n);
    }
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

// prompt passes' routed experts (AIT3_U), all experts in one launch a matrix. ns_nh_ait_moe_tiles groups the n routes
// ids [n] by expert (E experts) into order [n] and tiles [max_tiles][2] (max_tiles >= n / 64 + E), *ntiles on the device.
int ns_nh_ait_moe_tiles(ns_gpu* g, const int32_t* ids, int64_t n, int64_t E, int32_t* order, int32_t* tiles, int32_t* ntiles, int64_t max_tiles) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (n <= 0) return 0;
    ait3_tiles_k<<<1, 1024, (size_t) (3 * E) * sizeof(int), g->q>>>(ids, (int) n, (int) E, order, tiles, ntiles, (int) max_tiles);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

// glu: gate at wptrs[p], up at wptrs[p] + up_off -> y [p][n_out] = silu(gate) * up (K = n_in), else one matrix. Route
// p's activation row of xp (ns_nh_ait_prep of x_rows rows): p / kk, or p when kk = 0. 1: a shape it does not take.
int ns_nh_ait_moe_gemm(ns_gpu* g, int type, int glu, const void* wptrs, int64_t up_off, const int32_t* order, const int32_t* tiles,
                       const int32_t* ntiles, int64_t max_tiles, int64_t kk, const void* xp, int64_t x_rows, float* y, int64_t n_in,
                       int64_t n_out) {
    if (type != AIT3_U || n_out % 64 != 0 || (n_in != 2048 && n_in != 512)) return 1;
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (max_tiles <= 0) return 0;
    const int8_t* q = (const int8_t*) xp;
    const float* sc = (const float*) (((uintptr_t) xp + (size_t) (x_rows * n_in) + 15) & ~(uintptr_t) 15);
    const dim3 grid((unsigned) (n_out / 64), (unsigned) max_tiles), block(128);
    const auto* wp = (const unsigned long long*) wptrs;
    // NS_AIT_GEMM_V (default 1): 2 = the activations staged in shared memory, 8 warps a block (measured slower at
    // 1,024-row chunks: 10K prompt experts 1,255 against 901 ms; equal at 2,048); 1 = each warp reads them itself
    static const int ver = getenv("NS_AIT_GEMM_V") ? atoi(getenv("NS_AIT_GEMM_V")) : 1;
    if (ver == 2 && n_out % 128 == 0) {
        constexpr int W = 8;
        const int sm2 = 2 * (W * (glu ? 2 : 1) * ST3 + GT_BN * GB_ST + GT_BN * 4);
        const dim3 g2((unsigned) (n_out / (16 * W)), (unsigned) max_tiles), b2(W * 32);
#define NS_GEMM2_RUN(GL, KK)                                                                                              \
    do {                                                                                                                  \
        static bool raised = false;                                                                                       \
        if (!raised) {                                                                                                    \
            NS_CU(cudaFuncSetAttribute(ait3_moe_gemm2_k<GL, KK, W>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm2));   \
            raised = true;                                                                                                \
        }                                                                                                                 \
        ait3_moe_gemm2_k<GL, KK, W><<<g2, b2, sm2, g->q>>>(wp, GL ? up_off : 0, order, tiles, ntiles, (int) kk, q, sc, y, (int) n_out); \
    } while (0)
        if (glu && n_in == 2048) NS_GEMM2_RUN(true, 2048);
        else if (glu) NS_GEMM2_RUN(true, 512);
        else if (n_in == 2048) NS_GEMM2_RUN(false, 2048);
        else NS_GEMM2_RUN(false, 512);
#undef NS_GEMM2_RUN
        NS_LAUNCH_CHECK();
        return 0;
    }
    const int smem = 4 * 2 * (glu ? 2 : 1) * ST3;
    if (glu && n_in == 2048) ait3_moe_gemm_k<true, 2048><<<grid, block, smem, g->q>>>(wp, up_off, order, tiles, ntiles, (int) kk, q, sc, y, (int) n_out);
    else if (glu) ait3_moe_gemm_k<true, 512><<<grid, block, smem, g->q>>>(wp, up_off, order, tiles, ntiles, (int) kk, q, sc, y, (int) n_out);
    else if (n_in == 2048) ait3_moe_gemm_k<false, 2048><<<grid, block, smem, g->q>>>(wp, 0, order, tiles, ntiles, (int) kk, q, sc, y, (int) n_out);
    else ait3_moe_gemm_k<false, 512><<<grid, block, smem, g->q>>>(wp, 0, order, tiles, ntiles, (int) kk, q, sc, y, (int) n_out);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

// y [T][n_out] = x [T][n_in] W^T for an AIT5_U or AI65NL matrix on the tensor cores, T 1..8: xp from
// ns_nh_ait_prep_frag(x, T, n_in).
// 0 when taken, 1 when the shape is not one it takes
int ns_nh_ait_mma(ns_gpu* g, int type, const void* w, const void* xp, float* y, int64_t n_in, int64_t n_out, int64_t T) {
    if ((type != AIT5_U && type != AI65NL && type != AIT3_U2_512 && type != AIT4_U2_512) || T < 1 || T > 8 || n_out % 16 != 0 || n_in % 256 != 0 ||
        ((uintptr_t) w & 15))
        return 1;
    if ((type == AIT3_U2_512 || type == AIT4_U2_512) && n_in % 512 != 0) return 1;
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    const int8_t* q = (const int8_t*) xp;
    const float* sc = (const float*) (((uintptr_t) xp + (size_t) (T * n_in) + 15) & ~(uintptr_t) 15);
    const int nk = (int) (n_in / 128);
    if (type == AIT3_U2_512 || type == AIT4_U2_512) {
        // (the reduction, 3 x 4 x 32 floats, fits in the rings)
        if (type == AIT3_U2_512) {
            constexpr int smem = 4 * 2 * (32 + 768);
            aitu2_mma_k<3, 4><<<(unsigned) (n_out / 16), 128, smem, g->q>>>((const uint8_t*) w, q, sc, y, (int) n_out, (int) T, (int) n_in);
        } else {
            constexpr int smem = 4 * 2 * (32 + 1024);
            aitu2_mma_k<4, 4><<<(unsigned) (n_out / 16), 128, smem, g->q>>>((const uint8_t*) w, q, sc, y, (int) n_out, (int) T, (int) n_in);
        }
        NS_LAUNCH_CHECK();
        return 0;
    }
    if (type == AI65NL) {
        static bool lut_made[64] = {};
        if (g->dev >= 0 && g->dev < 64 && !lut_made[g->dev]) {
            ai65_lut_k<<<8, 256, 0, g->q>>>();
            lut_made[g->dev] = true;
        }
        if (nk % 4 != 0 && nk % 3 == 0) {
            constexpr int smem = 4096 + 3 * 2 * U65;
            ai65_mma_k<3><<<(unsigned) (n_out / 16), 96, smem, g->q>>>((const uint8_t*) w, q, sc, y, (int) n_out, (int) T, (int) n_in);
        } else {
            constexpr int smem = 4096 + 4 * 2 * U65;
            ai65_mma_k<4><<<(unsigned) (n_out / 16), 128, smem, g->q>>>((const uint8_t*) w, q, sc, y, (int) n_out, (int) T, (int) n_in);
        }
        NS_LAUNCH_CHECK();
        return 0;
    }
    if (nk % 4 != 0 && nk % 3 == 0) {
        constexpr int smem = 3 * 2 * U5;
        ait5_mma_k<3><<<(unsigned) (n_out / 16), 96, smem, g->q>>>((const uint8_t*) w, q, sc, y, (int) n_out, (int) T, (int) n_in);
    } else {
        constexpr int smem = 4 * 2 * U5;
        ait5_mma_k<4><<<(unsigned) (n_out / 16), 128, smem, g->q>>>((const uint8_t*) w, q, sc, y, (int) n_out, (int) T, (int) n_in);
    }
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

}  // extern "C"
