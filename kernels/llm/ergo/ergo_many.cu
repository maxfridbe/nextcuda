// ergo_many.cu: the routed experts of a prompt: a matrix times tens to hundreds of rows. q35_tiles.cu has tile products, but
// not IQ1_M, and with a scale a 128 activations; these keep the Q8_1 rows' scale a 32, so a prompt's values are the decode products'.
// A thread block takes 32 matrix rows and up to 64 input rows: its 256 threads decode a 256-block of each matrix row into
// shared memory (a piece of 32 a thread), then warp w multiplies them with input rows 8 w .. 8 w + 7 (mma m16n8k32).
#include "ns.h"
#include "ns_internal.hpp"
#include "ergo.h"
#include "nh_blocks.cuh"

#include <cuda_fp16.h>
#include <string>

namespace {

using nsq::Fmt;
using nsq::Q8_1;
using nsq::Sub;

constexpr int MR = 32, XR = 64, TILES = 128;
constexpr int SW = 68;                                  // a stage row's words: 64, and 4 so that a fragment's 8 rows x 4 words lie in 32 banks

struct Tile {
    const uint8_t* w;
    int e0, n;                                          // entries e0 .. e0 + n - 1
};
// (kernel parameters hold 4 KB)
struct Tiles {
    Tile t[TILES];
};

__device__ __forceinline__ void mma(int (&c)[4], int a0, int a1, int a2, int a3, int b0, int b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template<int T>
__global__ void __launch_bounds__(256) many_k(const Tiles ts, const int32_t* __restrict__ xrow, const Q8_1* __restrict__ x, float* __restrict__ y, int n_in, int n_out) {
    constexpr bool two = nsq::Halves<T>::v, mins = Fmt<T>::mins == 1;
    __shared__ int st[MR * SW];
    __shared__ float2 sc[MR * 8];
    __shared__ float mn[mins ? MR * 8 : 1];
    const Tile t = ts.t[blockIdx.y];
    const int row0 = blockIdx.x * MR, me = threadIdx.x, lane = me & 31, wid = me >> 5, nsb = n_in / 256, nsub = n_in / 32;
    const size_t rb = (size_t) nsb * Fmt<T>::bytes;
    const uint8_t* mine = t.w + (size_t) (row0 + (me >> 3)) * rb;
    const int g = lane & 3, ra = lane >> 2, e = wid * 8;
    // the B fragment's input row, and the two whose outputs this lane keeps
    const int cb = e + ra, c0 = e + 2 * g, c1 = c0 + 1;
    const bool on = e < t.n, hb = cb < t.n, h0 = c0 < t.n, h1 = c1 < t.n;
    auto at = [&](int c) { return x + (size_t) (xrow ? xrow[t.e0 + c] : t.e0 + c) * nsub; };
    const Q8_1 *xb = hb ? at(cb) : nullptr, *x0 = h0 ? at(c0) : nullptr, *x1 = h1 ? at(c1) : nullptr;
    float acc[MR / 16][4] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        {
            Sub s;
            const int p = me & 7;
            nsq::sub<T>(mine + (size_t) sb * Fmt<T>::bytes, p, s);
            __syncthreads();                            // (the step before has read the stage)
            int* to = st + (me >> 3) * SW + p * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) to[i] = s.v[i];
            sc[(me >> 3) * 8 + p] = make_float2(s.s0, s.s1);
            if (mins) mn[(me >> 3) * 8 + p] = s.m0;
            __syncthreads();
        }
        if (!on) continue;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int j = sb * 8 + p;
            const int b0 = hb ? ((const int*) xb[j].qs)[g] : 0, b1 = hb ? ((const int*) xb[j].qs)[g + 4] : 0;
            const float2 d0 = h0 ? __half22float2(x0[j].ds) : make_float2(0.f, 0.f), d1 = h1 ? __half22float2(x1[j].ds) : make_float2(0.f, 0.f);
#pragma unroll
            for (int m = 0; m < MR / 16; ++m) {
                const int r0 = 16 * m + ra, r1 = r0 + 8;
                const int *a = st + r0 * SW + 8 * p + g, *b = st + r1 * SW + 8 * p + g;
                const float2 s0 = sc[r0 * 8 + p], s1 = sc[r1 * 8 + p];
                float v[4];
                int c[4] = {0, 0, 0, 0};
                if (two) {
                    int h[4] = {0, 0, 0, 0};
                    mma(c, a[0], b[0], 0, 0, b0, 0);
                    mma(h, 0, 0, a[4], b[4], 0, b1);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 s = i < 2 ? s0 : s1;
                        v[i] = __fmul_rn(i & 1 ? d1.x : d0.x, __fmaf_rn(s.y, (float) h[i], __fmul_rn(s.x, (float) c[i])));
                    }
                } else {
                    mma(c, a[0], b[0], a[4], b[4], b0, b1);
#pragma unroll
                    for (int i = 0; i < 4; ++i) v[i] = __fmul_rn(i & 1 ? d1.x : d0.x, __fmul_rn(i < 2 ? s0.x : s1.x, (float) c[i]));
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (mins) v[i] = __fmaf_rn(mn[(i < 2 ? r0 : r1) * 8 + p], i & 1 ? d1.y : d0.y, v[i]);
                    acc[m][i] = __fadd_rn(acc[m][i], v[i]);
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MR / 16; ++m) {
        const int r = row0 + 16 * m + ra;
        if (h0) y[(size_t) (t.e0 + c0) * n_out + r] = acc[m][0], y[(size_t) (t.e0 + c0) * n_out + r + 8] = acc[m][2];
        if (h1) y[(size_t) (t.e0 + c1) * n_out + r] = acc[m][1], y[(size_t) (t.e0 + c1) * n_out + r + 8] = acc[m][3];
    }
}

}  // namespace

extern "C" int ns_llm_ergo_experts_many(ns_gpu* g, int type, const uint64_t* wptrs, const int32_t* first, const int32_t* xrow, const void* xq, float* y,
                                        int64_t n_in, int64_t n_out, int64_t groups) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (type != nsq::IQ1_M && type != nsq::IQ2_XXS && type != nsq::IQ1_S) return ns_fail("ns_llm_ergo_experts_many: experts of IQ1_M, IQ1_S or IQ2_XXS, not type " + std::to_string(type));
    if (n_in <= 0 || n_in % 256 != 0 || n_out <= 0 || n_out % MR != 0) return ns_fail("ns_llm_ergo_experts_many: whole blocks of 256 inputs, outputs by 32");
    const auto* x = (const Q8_1*) xq;
    static_assert(sizeof(Tiles) <= 3072, "the tiles go as a kernel parameter");
    Tiles ts;
    int n = 0;
    auto go = [&] {
        const dim3 grid((unsigned) (n_out / MR), (unsigned) n);
        if (type == nsq::IQ1_M) many_k<nsq::IQ1_M><<<grid, 256, 0, g->q>>>(ts, xrow, x, y, (int) n_in, (int) n_out);
        else if (type == nsq::IQ2_XXS) many_k<nsq::IQ2_XXS><<<grid, 256, 0, g->q>>>(ts, xrow, x, y, (int) n_in, (int) n_out);
        else many_k<nsq::IQ1_S><<<grid, 256, 0, g->q>>>(ts, xrow, x, y, (int) n_in, (int) n_out);
        n = 0;
    };
    for (int64_t e = 0; e < groups; ++e)
        for (int i = first[e]; i < first[e + 1]; i += XR) {
            ts.t[n++] = {(const uint8_t*) wptrs[e], i, first[e + 1] - i < XR ? first[e + 1] - i : XR};
            if (n == TILES) go();
        }
    if (n) go();
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}
