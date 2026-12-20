// attn.cu: H3's attention in one fused kernel (silo.h), started from Qwen-Image 2.1's silo (image/qwenimage21/silo/
// attn.cu, its second kernel): 128 query rows a block on mma.sync m16n8k16, the scores of a tile of 64 keys never
// leave registers, the softmax is online, keys and values come by cp.async a tile ahead. Here in bfloat16 (the
// denoiser, heads of 128) as well as half (the video decoder, heads of 64), and over a batch of sequences (its tiles).
// The shared nsd_attention writes a float32 score table and a 16-bit probability table through DRAM: 6 bytes a pair.
#include "ns.h"
#include "ns_internal.hpp"
#include "silo.h"
#include "silo.hpp"

#include <cmath>

namespace {

constexpr int BQ = 128, BK = 64, THREADS = 256;

// OVER: SQ queries of their own row stride over the S keys and values (one sequence); else the S rows over themselves
template <class T, int D, bool OVER = false>
__global__ void __launch_bounds__(THREADS) flash_k(const T* __restrict__ q, const T* __restrict__ k, const T* __restrict__ v, T* __restrict__ out,
                                                   int S, int H, long stride, float scale_log2, int SQ, long qstride_) {
    extern __shared__ __align__(128) unsigned char sm[];
    constexpr int CH = D / 8, TILE = BK * D * 2, KKS = D / 16, NDS = D / 8;   // 16-byte chunks a row, a tile's bytes
    constexpr int LOADS = BK * CH / THREADS;
    const uint32_t sb = smem_u32(sm);   // K stage 0, K stage 1, V stage 0, V stage 1
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int r0 = blockIdx.x * BQ + warp * 16 + g, r1 = r0 + 8;
    const int h = blockIdx.y;
    const int nq = OVER ? SQ : S;
    const long qs = OVER ? qstride_ : stride;
    const long base = (long) blockIdx.z * S * stride + (long) h * D;
    q += base; k += base; v += base;   // (OVER: one sequence, so h * D alone)
    // (row, chunk) of a tile: the chunk's low 3 bits XORed with the row's, ldmatrix's 8 rows on 8 bank groups
    auto sw = [](int row, int chunk) -> uint32_t { return (uint32_t) (row * (D * 2) + ((chunk ^ (row & 7)) << 4)); };

    uint32_t qa[KKS][4];
#pragma unroll
    for (int kk = 0; kk < KKS; ++kk) {
        const int d = kk * 16 + 2 * t;
        qa[kk][0] = r0 < nq ? *reinterpret_cast<const uint32_t*>(q + r0 * qs + d) : 0u;
        qa[kk][1] = r1 < nq ? *reinterpret_cast<const uint32_t*>(q + r1 * qs + d) : 0u;
        qa[kk][2] = r0 < nq ? *reinterpret_cast<const uint32_t*>(q + r0 * qs + d + 8) : 0u;
        qa[kk][3] = r1 < nq ? *reinterpret_cast<const uint32_t*>(q + r1 * qs + d + 8) : 0u;
    }
    float o[NDS][4];
#pragma unroll
    for (int i = 0; i < NDS; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    const int tiles = (S + BK - 1) / BK;
    auto load = [&](int st, int kt0) {
#pragma unroll
        for (int i = 0; i < LOADS; ++i) {
            const int idx = tid + i * THREADS, row = idx / CH, c = idx % CH, key = kt0 + row;
            const bool ok = key < S;
            const long off = (long) (ok ? key : 0) * stride + c * 8;
            cp16(sb + st * TILE + sw(row, c), k + off, ok);
            cp16(sb + (2 + st) * TILE + sw(row, c), v + off, ok);
        }
        cp_commit();
    };
    load(0, 0);
    for (int j = 0; j < tiles; ++j) {
        const int kt0 = j * BK, st = j & 1;
        if (j + 1 < tiles) {
            load(st ^ 1, kt0 + BK);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        const uint32_t ks = sb + st * TILE, vs = sb + (2 + st) * TILE;

        // S = Q K^T: 8 blocks of 8 keys
        float s[8][4];
#pragma unroll
        for (int nb = 0; nb < 8; ++nb) s[nb][0] = s[nb][1] = s[nb][2] = s[nb][3] = 0.0f;
#pragma unroll
        for (int kk = 0; kk < KKS; ++kk) {
#pragma unroll
            for (int nb = 0; nb < 8; nb += 2) {
                uint32_t b[4];
                ldsm4(b[0], b[1], b[2], b[3], ks + sw(nb * 8 + (lane & 7) + ((lane >> 4) << 3), kk * 2 + ((lane >> 3) & 1)));
                Ty<T>::mma(s[nb], qa[kk], b[0], b[1]);
                Ty<T>::mma(s[nb + 1], qa[kk], b[2], b[3]);
            }
        }
        // only the last tile can reach past the keys
        if (kt0 + BK > S) {
#pragma unroll
            for (int nb = 0; nb < 8; ++nb)
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    if (kt0 + nb * 8 + 2 * t + (e & 1) >= S) s[nb][e] = -INFINITY;
        }
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            mx0 = fmaxf(mx0, fmaxf(s[nb][0], s[nb][1]));
            mx1 = fmaxf(mx1, fmaxf(s[nb][2], s[nb][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        // m: the running maxima in log2 units
        const float n0 = fmaxf(m0, mx0 * scale_log2), n1 = fmaxf(m1, mx1 * scale_log2);
        const float a0 = exp2f(m0 - n0), a1 = exp2f(m1 - n1);
        m0 = n0;
        m1 = n1;
        l0 *= a0;
        l1 *= a1;
        // the output rescaled only when a row's maximum moved (after the first tiles it rarely does)
        if (!__all_sync(0xffffffffu, a0 == 1.0f && a1 == 1.0f)) {
#pragma unroll
            for (int i = 0; i < NDS; ++i) {
                o[i][0] *= a0; o[i][1] *= a0;
                o[i][2] *= a1; o[i][3] *= a1;
            }
        }
#pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            s[nb][0] = exp2f(fmaf(s[nb][0], scale_log2, -n0));
            s[nb][1] = exp2f(fmaf(s[nb][1], scale_log2, -n0));
            s[nb][2] = exp2f(fmaf(s[nb][2], scale_log2, -n1));
            s[nb][3] = exp2f(fmaf(s[nb][3], scale_log2, -n1));
            l0 += s[nb][0] + s[nb][1];
            l1 += s[nb][2] + s[nb][3];
        }
        // O += P V, 16 keys a step (P's accumulator layout is the A layout)
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const uint32_t pa[4] = {Ty<T>::pack(s[2 * jj][0], s[2 * jj][1]), Ty<T>::pack(s[2 * jj][2], s[2 * jj][3]),
                                    Ty<T>::pack(s[2 * jj + 1][0], s[2 * jj + 1][1]), Ty<T>::pack(s[2 * jj + 1][2], s[2 * jj + 1][3])};
#pragma unroll
            for (int nd = 0; nd < NDS; nd += 2) {
                uint32_t b[4];
                ldsm4t(b[0], b[1], b[2], b[3], vs + sw(16 * jj + (lane & 7) + (((lane >> 3) & 1) << 3), nd + (lane >> 4)));
                Ty<T>::mma(o[nd], pa, b[0], b[1]);
                Ty<T>::mma(o[nd + 1], pa, b[2], b[3]);
            }
        }
        // every warp done with this stage before the next iteration's copy writes over it
        __syncthreads();
    }
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float i0 = 1.0f / l0, i1 = 1.0f / l1;
    const long ow = (long) H * D;
    T* ob = out + (long) blockIdx.z * S * ow + (long) h * D;
#pragma unroll
    for (int nd = 0; nd < NDS; ++nd) {
        const int d = nd * 8 + 2 * t;
        if (r0 < nq) *reinterpret_cast<uint32_t*>(ob + r0 * ow + d) = Ty<T>::pack(o[nd][0] * i0, o[nd][1] * i0);
        if (r1 < nq) *reinterpret_cast<uint32_t*>(ob + r1 * ow + d) = Ty<T>::pack(o[nd][2] * i1, o[nd][3] * i1);
    }
}

template <class T, int D, bool OVER = false>
int run(int dev, cudaStream_t st, const void* q, const void* k, const void* v, int64_t B, int64_t S, int64_t H, int64_t stride, void* out, int64_t SQ = 0,
        int64_t qstride = 0) {
    constexpr int SMEM = 4 * BK * D * 2;
    // the shared memory a block needs past 48 KiB, asked for once a card
    static bool set_on[16] = {};
    if (dev >= 16 || !set_on[dev]) {
        NS_CU(cudaFuncSetAttribute(flash_k<T, D, OVER>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
        if (dev < 16) set_on[dev] = true;
    }
    const float scale_log2 = (1.0f / sqrtf((float) D)) * 1.4426950408889634f;
    const dim3 grid((unsigned) (((OVER ? SQ : S) + BQ - 1) / BQ), (unsigned) H, (unsigned) B);
    flash_k<T, D, OVER><<<grid, THREADS, SMEM, st>>>((const T*) q, (const T*) k, (const T*) v, (T*) out, (int) S, (int) H, (long) stride, scale_log2, (int) SQ, (long) qstride);
    NS_LAUNCH_CHECK();
    return 0;
}

}  // namespace

extern "C" int ns_video_h3_silo_attention(int dev, void* stream, const void* q, const void* k, const void* v, int dt, int64_t B, int64_t S, int64_t H,
                                          int64_t D, int64_t stride, void* out) {
    if ((D != 64 && D != 128) || (dt != 1 && dt != 2) || stride % 8 || B < 1 || S < 1 || S > INT32_MAX / 2 || B > 65535 || H > 65535) return 1;
    if (((uintptr_t) q | (uintptr_t) k | (uintptr_t) v | (uintptr_t) out) & 15) return 1;
    NS_CU(cudaSetDevice(dev));
    const auto st = (cudaStream_t) stream;
    if (dt == 2) return D == 128 ? run<__nv_bfloat16, 128>(dev, st, q, k, v, B, S, H, stride, out) : run<__nv_bfloat16, 64>(dev, st, q, k, v, B, S, H, stride, out);
    return D == 128 ? run<__half, 128>(dev, st, q, k, v, B, S, H, stride, out) : run<__half, 64>(dev, st, q, k, v, B, S, H, stride, out);
}

extern "C" int ns_video_h3_silo_attention_over(int dev, void* stream, const void* q, int64_t Sq, int64_t qstride, const void* k, const void* v, int64_t S, int64_t stride,
                                               int dt, int64_t H, int64_t D, void* out) {
    if ((D != 64 && D != 128) || (dt != 1 && dt != 2) || stride % 8 || qstride % 8 || Sq < 1 || S < 1 || S > INT32_MAX / 2 || Sq > INT32_MAX / 2 || H > 65535) return 1;
    if (((uintptr_t) q | (uintptr_t) k | (uintptr_t) v | (uintptr_t) out) & 15) return 1;
    NS_CU(cudaSetDevice(dev));
    const auto st = (cudaStream_t) stream;
    if (dt == 2) return D == 128 ? run<__nv_bfloat16, 128, true>(dev, st, q, k, v, 1, S, H, stride, out, Sq, qstride)
                                 : run<__nv_bfloat16, 64, true>(dev, st, q, k, v, 1, S, H, stride, out, Sq, qstride);
    return D == 128 ? run<__half, 128, true>(dev, st, q, k, v, 1, S, H, stride, out, Sq, qstride) : run<__half, 64, true>(dev, st, q, k, v, 1, S, H, stride, out, Sq, qstride);
}
