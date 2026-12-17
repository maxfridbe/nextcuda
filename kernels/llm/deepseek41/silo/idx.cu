// idx.cu: the deepseek41 silo's indexer scores for passes of a few rows (silo.h: ns_ds41s_idx_score) - a decode step and a
// draft's check. The engine's idx_score_k (ds41.cu) bit for bit with the work turned round: there a thread a key, its H
// heads' dots in turn (a 10K context's 2,500 keys of an indexer layer: 10 blocks on a 48-SM card, each thread reading its
// key H times); here a warp a key, a lane a head (H <= 32), the key read once into shared memory and read there by all the
// lanes at once, the query transposed ([D/4][H]) so that the lanes read side by side. Each lane's dot is idx_score_k's
// expression over the same float4s in the same order; the heads' sum is then made in head order from the lanes' dots
// (shuffles), the same expression again. The candidate blocks' bits and the visible / picked rules as there, for the
// block's keys.
#include "ns.h"
#include "ns_internal.hpp"
#include "silo.h"

#include <cmath>
#include <string>

namespace {

constexpr int WARPS = 8, KEYS = 32;          // a block: WARPS warps, KEYS keys (each warp every WARPS-th)
constexpr int MAXH = 32, MAXD = 128, MAXBLK = 64;  // (bits for the candidate blocks a block's keys meet)

__global__ void __launch_bounds__(32 * WARPS) idx1_k(const float* iq, const float* w, const float* keys, int64_t ks, int64_t koff, float* score, int64_t H,
                                                     int64_t D, int64_t n, int64_t ld, int64_t pos0, int64_t ratio, const int32_t* cand, int64_t nc,
                                                     int64_t blk) {
    __shared__ float4 qt[MAXD / 4][MAXH + 1];   // the query transposed: [c][h] (a row's pad: the stores of c, c + 1 in other banks)
    __shared__ float4 kr[WARPS][MAXD / 4];      // each warp's key
    __shared__ uint32_t bits[(MAXBLK + 31) / 32];
    const int64_t t = blockIdx.y, j0 = (int64_t) blockIdx.x * KEYS;
    const int lane = threadIdx.x, wp = threadIdx.y, tid = wp * 32 + lane;
    const int64_t C = D / 4;
    const float4* qr = (const float4*) (iq + t * H * D);
    for (int64_t i = tid; i < H * C; i += 32 * WARPS) qt[i % C][i / C] = qr[i];
    const int64_t b0 = j0 / blk, b1 = (j0 + KEYS - 1) / blk;
    if (cand) {
        for (int64_t i = tid; i <= (b1 - b0) >> 5; i += 32 * WARPS) bits[i] = 0;  // a thread a word
        __syncthreads();
        for (int64_t c = tid; c < nc; c += 32 * WARPS) {
            const int64_t b = cand[t * nc + c];
            if (b >= b0 && b <= b1) atomicOr(&bits[(b - b0) >> 5], 1u << ((b - b0) & 31));
        }
    }
    __syncthreads();
    const float wh = lane < H ? w[t * H + lane] : 0.f;
    for (int kk = wp; kk < KEYS; kk += WARPS) {
        const int64_t j = j0 + kk;
        if (j >= n) break;
        const bool visible = j < (pos0 + t + 1) / ratio;
        const bool picked = !cand || ((bits[(j / blk - b0) >> 5] >> ((j / blk - b0) & 31)) & 1u);
        float s = -INFINITY;
        if (visible && picked) {
            const float4* k = (const float4*) (keys + j * ks + koff);
            for (int64_t c = lane; c < C; c += 32) kr[wp][c] = k[c];
            __syncwarp();
            float d = 0.f;
            if (lane < H) {
                for (int64_t c = 0; c < C; ++c) {
                    const float4 a = qt[c][lane], v = kr[wp][c];
                    d += a.x * v.x + a.y * v.y + a.z * v.z + a.w * v.w;
                }
            }
            s = 0.f;
            for (int64_t h = 0; h < H; ++h) {
                const float dh = __shfl_sync(0xffffffffu, d, (int) h);
                const float wv = __shfl_sync(0xffffffffu, wh, (int) h);
                s += fmaxf(dh, 0.f) * wv;
            }
            __syncwarp();
        }
        if (lane == 0) score[t * ld + j] = s;
    }
}

}  // namespace

extern "C" {

int ns_ds41s_idx_score_supported(int64_t T, int64_t H, int64_t D, int64_t blk) {
    return T >= 1 && T < 16 && H >= 1 && H <= MAXH && D >= 4 && D % 4 == 0 && D <= MAXD && blk >= 1 && (KEYS - 1) / blk + 2 <= MAXBLK;
}

int ns_ds41s_idx_score(ns_gpu* g, const float* iq, const float* w, const float* keys, int64_t ks, int64_t koff, float* score, int64_t T, int64_t H, int64_t D,
                       int64_t n, int64_t ld, int64_t pos0, int64_t ratio, const int32_t* cand, int64_t nc, int64_t blk) {
    NS_TRY
    if (T <= 0 || n <= 0) return 0;
    if (!ns_ds41s_idx_score_supported(T, H, D, cand ? blk : 1) || ratio <= 0 || (ks & 3) || (koff & 3)) return ns_fail("ns_ds41s_idx_score: a shape it does not take");
    NS_CU(cudaSetDevice(g->dev));
    idx1_k<<<dim3((unsigned) ((n + KEYS - 1) / KEYS), (unsigned) T), dim3(32, WARPS), 0, g->q>>>(iq, w, keys, ks, koff, score, H, D, n, ld, pos0, ratio, cand, nc,
                                                                                               cand ? blk : 1);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

}  // extern "C"
