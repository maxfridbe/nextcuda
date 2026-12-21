// conv.cu: Cosmos3-Edge's silo (dist/silo/libnextcuda-cosmos3.so) - the Wan 2.2 VAE's convolutions as an implicit GEMM.
//
// The shared nsd_conv3d_ex unfolds a convolution's windows into a matrix (im2col, an element a thread) and multiplies
// it with cuBLAS: on the official image-to-video example (832 x 480, 121 frames) the unfolding was 23 s of a 41 s
// decode. Here the windows are gathered straight into shared memory as the product's A operand, 16 bytes at a time,
// and multiplied on mma.sync m16n8k16 bfloat16 with float32 sums (cuBLAS's numbers): no unfolded matrix, no separate
// bias pass. Started as a copy of Qwen-Image 2.1's silo product (kernels/image/qwenimage21/silo/gemm.cu): its cp.async
// pipeline, swizzled shared memory and tile order, its half operands made bfloat16 and its 2-D gather made a
// strided 3-D one.
#include "ns.h"
#include "ns_internal.hpp"

#include <cuda_bf16.h>
#include <cstdint>

namespace {

#ifndef C3_GROUP
#define C3_GROUP 8
#endif

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }

// a 16-byte copy, zero-filled when `ok` is false (src is then not read)
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// A gathered from a channels-last volume x [T, H, W, Ci] for a kt x kh x kw convolution, no padding, strides
// (st, sh, sw): row m = output voxel (ot, oy, ox) of [To, Ho, Wo], k = ((it * kh + iy) * kw + ix) * Ci + ci
struct ConvA {
    const __nv_bfloat16* x;
    int H, W, Ci, kh, kw, st, sh, sw, Ho, Wo, M, K;
    struct Row { long base; bool ok; };
    __device__ Row row(int m) const {
        const int mm = min(m, M - 1);
        const int ox = mm % Wo, oy = (mm / Wo) % Ho, ot = mm / (Wo * Ho);
        return {(((long) ot * st * H + (long) oy * sh) * W + (long) ox * sw) * Ci, m < M};
    }
};

// A thread's place in K as the stages walk it (k = kt * BK + its chunk's 8 values, kt rising by one a stage): the tap
// and channel kept and stepped, not divided out of k at every load. Taps need Ci >= BK (one step crosses one tap at most).
struct KWalk {
    int k, ci, ix, iy, it;
    long off;  // the tap's offset in x plus ci
    __device__ void start(const ConvA& a, int k0) {
        k = k0;
        const int tap = k0 / a.Ci;
        ci = k0 - tap * a.Ci;
        ix = tap % a.kw; iy = (tap / a.kw) % a.kh; it = tap / (a.kw * a.kh);
        off = (((long) it * a.H + iy) * a.W + ix) * a.Ci + ci;
    }
    __device__ void step(const ConvA& a, int bk) {
        k += bk;
        ci += bk;
        if (ci >= a.Ci) {
            ci -= a.Ci;
            if (++ix == a.kw) { ix = 0; if (++iy == a.kh) { iy = 0; ++it; } }
            off = (((long) it * a.H + iy) * a.W + ix) * a.Ci + ci;
        } else {
            off += bk;
        }
    }
};

// A tile shape: BM x BN outputs a block, BK deep a stage, warps WR x WC (each (BM / WR) x (BN / WC) outputs)
template <int BM_, int BN_, int BK_, int WR_, int WC_, int STAGES_>
struct Shape {
    static constexpr int BM = BM_, BN = BN_, BK = BK_, WR = WR_, WC = WC_, STAGES = STAGES_;
    static constexpr int THREADS = WR * WC * 32;
    static constexpr int TM = BM / WR, TN = BN / WC;
    static constexpr int MI = TM / 16, NI = TN / 8;
    static constexpr int CH = BK / 8;
    static constexpr int A_HALVES = BM * BK, B_HALVES = BN * BK;
    static constexpr int ACH = BM * CH / THREADS, BCH = BN * CH / THREADS;
    static constexpr int SMEM = STAGES * (A_HALVES + B_HALVES) * 2;
    static_assert(BM * CH % THREADS == 0 && BN * CH % THREADS == 0, "whole chunks a thread");
    static_assert(MI >= 1 && NI % 2 == 0, "warp tile");
    static __device__ __forceinline__ uint32_t swz(int row, int chunk) {
        if (CH == 4) return (uint32_t) (row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4));
        return (uint32_t) (row * (CH * 16) + ((chunk ^ (row & 7)) << 4));
    }
};

// out [M, N] bfloat16 = A . w^T + bias (float32, added before the one rounding); w [N, K] bfloat16
template <class S>
__global__ void __launch_bounds__(S::THREADS) conv_k(ConvA a, const __nv_bfloat16* __restrict__ w, int N, int K, const float* __restrict__ bias,
                                                     __nv_bfloat16* __restrict__ out) {
    extern __shared__ __align__(128) unsigned char smem[];
    constexpr int BM = S::BM, BN = S::BN, BK = S::BK, STAGES = S::STAGES, MI = S::MI, NI = S::NI, CH = S::CH;
    constexpr int STAGE_BYTES = (S::A_HALVES + S::B_HALVES) * 2;
    const uint32_t sbase = smem_u32(smem);
    const int M = a.M;
    const int mt = (M + BM - 1) / BM, nt = (N + BN - 1) / BN;
    const int bid = blockIdx.x, width = C3_GROUP * nt, group = bid / width, first = group * C3_GROUP, gsz = min(mt - first, C3_GROUP);
    const int tm = first + (bid % width) % gsz, tn = (bid % width) / gsz;
    const int m0 = tm * BM, n0 = tn * BN;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int lc = tid % CH;
    ConvA::Row ar[S::ACH];
#pragma unroll
    for (int i = 0; i < S::ACH; ++i) ar[i] = a.row(m0 + (tid + i * S::THREADS) / CH);
    const __nv_bfloat16* wp[S::BCH];
    bool wok[S::BCH];
#pragma unroll
    for (int i = 0; i < S::BCH; ++i) {
        const int n = n0 + (tid + i * S::THREADS) / CH;
        wok[i] = n < N;
        wp[i] = w + (long) min(n, N - 1) * K;
    }
    const int KT = (K + BK - 1) / BK;

    KWalk kw_;
    kw_.start(a, lc * 8);
    // called once a stage with kt = 0, 1, 2, ... in order: the walk steps BK after each
    auto load = [&](int stage, int) {
        const uint32_t sa = sbase + stage * STAGE_BYTES, sb = sa + S::A_HALVES * 2;
        const int k = kw_.k;
        const bool kin = k < K;
#pragma unroll
        for (int i = 0; i < S::ACH; ++i) {
            const bool ok = kin && ar[i].ok;
            cp16(sa + S::swz((tid + i * S::THREADS) / CH, lc), ok ? a.x + ar[i].base + kw_.off : a.x, ok);
        }
        kw_.step(a, BK);
#pragma unroll
        for (int i = 0; i < S::BCH; ++i) cp16(sb + S::swz((tid + i * S::THREADS) / CH, lc), kin && wok[i] ? wp[i] + k : w, kin && wok[i]);
    };

    const int wm = (warp / S::WC) * S::TM, wn = (warp % S::WC) * S::TN;
    float acc[MI][NI][4];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NI; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < KT) load(s, s);
        cp_commit();
    }
    for (int kt = 0; kt < KT; ++kt) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        if (kt + STAGES - 1 < KT) load((kt + STAGES - 1) % STAGES, kt + STAGES - 1);
        cp_commit();
        const uint32_t sa = sbase + (kt % STAGES) * STAGE_BYTES, sb = sa + S::A_HALVES * 2;
#pragma unroll
        for (int ks = 0; ks < BK / 16; ++ks) {
            uint32_t af[MI][4], bf[NI][2];
#pragma unroll
            for (int i = 0; i < MI; ++i)
                ldsm_x4(af[i][0], af[i][1], af[i][2], af[i][3], sa + S::swz(wm + i * 16 + (lane & 15), ks * 2 + (lane >> 4)));
#pragma unroll
            for (int j = 0; j < NI / 2; ++j)
                ldsm_x4(bf[2 * j][0], bf[2 * j][1], bf[2 * j + 1][0], bf[2 * j + 1][1],
                        sb + S::swz(wn + j * 16 + (lane & 7) + ((lane >> 4) << 3), ks * 2 + ((lane >> 3) & 1)));
#pragma unroll
            for (int i = 0; i < MI; ++i)
#pragma unroll
                for (int j = 0; j < NI; ++j) mma_bf16(acc[i][j], af[i], bf[j][0], bf[j][1]);
        }
    }
    cp_wait<0>();

    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int j = 0; j < NI; ++j) {
        const int col = n0 + wn + j * 8 + 2 * t;
        if (col >= N) continue;
        const float b0 = bias ? bias[col] : 0.0f, b1 = bias ? bias[col + 1] : 0.0f;
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const int row = m0 + wm + i * 16 + g + hf * 8;
                if (row >= M) continue;
                *reinterpret_cast<__nv_bfloat162*>(out + (long) row * N + col) = __floats2bfloat162_rn(acc[i][j][2 * hf] + b0, acc[i][j][2 * hf + 1] + b1);
            }
    }
}

template <class S>
int launch(ns_gpu* g, const ConvA& a, const void* w, int64_t N, int64_t K, const float* bias, void* out) {
    static int set_on[16] = {};
    if (g->dev < 16 && !set_on[g->dev]) {
        NS_CU(cudaFuncSetAttribute(conv_k<S>, cudaFuncAttributeMaxDynamicSharedMemorySize, S::SMEM));
        set_on[g->dev] = 1;
    }
    const int64_t tiles = ((a.M + S::BM - 1) / S::BM) * ((N + S::BN - 1) / S::BN);
    conv_k<S><<<(unsigned) tiles, S::THREADS, S::SMEM, g->q>>>(a, (const __nv_bfloat16*) w, (int) N, (int) K, bias, (__nv_bfloat16*) out);
    NS_LAUNCH_CHECK();
    return 0;
}

// the tile shapes (Qwen-Image 2.1's silo's): the 5070 (sm_120) 128 x 128 with 4 warps of 64 x 64 and 3 stages - the
// fastest of nine on a 49-frame 832 x 480 decode (7.1 s; 128 x 256, 256 x 128, 64-deep stages, 4 stages: 7.3-8.4 s); the 3060 (sm_86) 128 x 256 with 8 warps of 64 x 64. A narrow output (the decoder's conv_out, 12 channels)
// takes 128 x 32 tiles: a 128-wide tile would be 90 % idle columns.
using Sm120 = Shape<128, 128, 32, 2, 2, 3>;
using Sm86 = Shape<128, 256, 32, 2, 4, 3>;
using Narrow = Shape<128, 32, 32, 4, 1, 4>;

int major_of(int dev) {
    static int major[16] = {};
    if (dev < 0 || dev >= 16) return 0;
    if (!major[dev]) cudaDeviceGetAttribute(&major[dev], cudaDevAttrComputeCapabilityMajor, dev);
    return major[dev];
}

// w [Co, Ci, kt, kh, kw] -> [Co, kt, kh, kw, Ci]
__global__ void reorder_k(const __nv_bfloat16* __restrict__ w, int64_t Co, int Ci, int kt, int kh, int kw, __nv_bfloat16* __restrict__ out) {
    const int64_t KK = (int64_t) kt * kh * kw * Ci;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Co * KK) return;
    const int64_t co = i / KK, j = i % KK;
    const int ci = (int) (j % Ci), tap = (int) (j / Ci), ix = tap % kw, iy = (tap / kw) % kh, it = tap / (kw * kh);
    out[i] = w[(((co * Ci + ci) * kt + it) * kh + iy) * kw + ix];
}

}  // namespace

extern "C" {

// Whether ns_video_cosmos3_silo_conv3d takes a convolution of Ci channels in, Co out: 1 yes, 0 no (the caller keeps
// the shared kernel and the weights' own layout)
int ns_video_cosmos3_silo_conv3d_takes(int64_t Ci, int64_t Co) { return Ci % 8 == 0 && Ci >= 32 && Co % 2 == 0 && Ci <= (1 << 20) ? 1 : 0; }

// The weights for ns_video_cosmos3_silo_conv3d: w [Co, Ci, kt, kh, kw] bfloat16 -> out [Co, kt, kh, kw, Ci]
int ns_video_cosmos3_silo_conv3d_weights(ns_gpu* g, const void* w, int64_t Co, int64_t Ci, int64_t kt, int64_t kh, int64_t kw, void* out) {
    NS_CU(cudaSetDevice(g->dev));
    const int64_t n = Co * Ci * kt * kh * kw;
    reorder_k<<<(unsigned) ((n + 255) / 256), 256, 0, g->q>>>((const __nv_bfloat16*) w, Co, (int) Ci, (int) kt, (int) kh, (int) kw, (__nv_bfloat16*) out);
    NS_LAUNCH_CHECK();
    return 0;
}

// A convolution, no padding, strides (st, sh, sw): x [T, H, W, Ci] bfloat16 channels last, w [Co, kt, kh, kw, Ci]
// (ns_video_cosmos3_silo_conv3d_weights), bias float32 [Co] or NULL -> out [To, Ho, Wo, Co] bfloat16, To = (T - kt) /
// st + 1 (Ho, Wo alike). nsd_conv3d_ex's contract, its weights reordered once. 1: a shape it does not take (nothing
// queued).
int ns_video_cosmos3_silo_conv3d(ns_gpu* g, const void* x, int64_t T, int64_t H, int64_t W, int64_t Ci, const void* w, int64_t Co, int64_t kt, int64_t kh,
                                 int64_t kw, int64_t st, int64_t sh, int64_t sw, const float* bias, void* out) {
    if (!ns_video_cosmos3_silo_conv3d_takes(Ci, Co)) return 1;
    const int64_t To = (T - kt) / st + 1, Ho = (H - kh) / sh + 1, Wo = (W - kw) / sw + 1, M = To * Ho * Wo, K = kt * kh * kw * Ci;
    if (To <= 0 || Ho <= 0 || Wo <= 0) return 0;
    if (M > INT32_MAX / 2 || K > INT32_MAX / 2) return 1;
    NS_CU(cudaSetDevice(g->dev));
    ConvA a{(const __nv_bfloat16*) x, (int) H, (int) W, (int) Ci, (int) kh, (int) kw, (int) st, (int) sh, (int) sw, (int) Ho, (int) Wo, (int) M, (int) K};
    if (Co <= 32) return launch<Narrow>(g, a, w, Co, K, bias, out);
    if (major_of(g->dev) >= 12) return launch<Sm120>(g, a, w, Co, K, bias, out);
    return launch<Sm86>(g, a, w, Co, K, bias, out);
}

}  // extern "C"
