// ns_hgemm.cu: Y [m][n] (float32) = alpha X [m][k] . W [n][k]^T, both half and k-contiguous (row strides ldx, ldw, ldy), on
// the tensor cores
// (mma.sync m16n8k16, float32 sums) - the prompt products' half GEMM where cuBLAS is not there (a single-model program
// ships without it: ns_cublas_lazy.cu) or NS_HGEMM=own asks for it. A block a 128 x 128 tile of Y, eight warps of 64 x 32,
// k in steps of 32 through a three-stage cp.async pipeline; the tiles' rows in shared memory with their 16-byte chunks
// XOR-swizzled by row pair, so the ldmatrix reads of eight rows meet no bank twice. m and n any (rows past them read as
// zero, never stored); k and the row strides of X and W multiples of 8 (the k past the last 32 reads as zero).
#include "ns.h"
#include "ns_internal.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int BM = 128, BN = 128, BK = 32, STAGES = 3, THREADS = 256;
constexpr int TILE = BM * BK;   // halves of one operand's stage (BM == BN)

__device__ __forceinline__ int swz(int row, int chunk) { return row * BK + ((chunk ^ ((row >> 1) & 3)) << 3); }

__device__ __forceinline__ void cp16(void* smem, const void* gmem, bool ok) {
    const uint32_t s = (uint32_t) __cvta_generic_to_shared(smem);
    const int n = ok ? 16 : 0;   // a row past m / n: 16 bytes of zeros
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(n));
}

__device__ __forceinline__ void ldm4(uint32_t (&r)[4], const void* smem) {
    const uint32_t s = (uint32_t) __cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}

__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(THREADS) hgemm_k(const __half* __restrict__ X, const __half* __restrict__ W, float* __restrict__ Y, int m, int n, int k,
                                                   int64_t ldx, int64_t ldw, int64_t ldy, float alpha, int64_t sx, int64_t sw, int64_t sy, int gq) {
    // batch z (blockIdx.z): X + z sx, W + (z / gq) sw (gq products share a W: grouped-query attention), Y + z sy
    X += blockIdx.z * sx;
    W += (blockIdx.z / gq) * sw;
    Y += blockIdx.z * sy;
    extern __shared__ __align__(128) __half sm[];
    __half* sa = sm;                       // [STAGES][BM][BK]
    __half* sb = sm + STAGES * TILE;       // [STAGES][BN][BK]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int wm = (warp >> 2) * 64, wn = (warp & 3) * 32;   // the warp's 64 x 32 of the tile
    const int nk = (k + BK - 1) / BK;

    // a stage: each operand 128 rows x 4 chunks of 16 bytes, two chunks a thread
    auto load = [&](int st, int kt) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c = tid + i * THREADS, row = c >> 2, ch = c & 3;
            const int gk = kt * BK + ch * 8;
            const int ra = m0 + row, rb = n0 + row;
            const bool kin = gk < k;
            cp16(sa + st * TILE + swz(row, ch), X + (int64_t) (ra < m ? ra : 0) * ldx + (kin ? gk : 0), ra < m && kin);
            cp16(sb + st * TILE + swz(row, ch), W + (int64_t) (rb < n ? rb : 0) * ldw + (kin ? gk : 0), rb < n && kin);
        }
    };

    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < nk) load(s, s);
        asm volatile("cp.async.commit_group;\n");
    }
    for (int kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(STAGES - 2));
        __syncthreads();
        // the next stage's loads before this one's products (its buffer was read two steps ago)
        if (kt + STAGES - 1 < nk) load((kt + STAGES - 1) % STAGES, kt + STAGES - 1);
        asm volatile("cp.async.commit_group;\n");
        const __half* A = sa + (kt % STAGES) * TILE;
        const __half* B = sb + (kt % STAGES) * TILE;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {   // two k16 steps of the 32
            uint32_t af[4][4], bf[2][4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {   // A: row lane % 16 of the m16 tile, chunk ks * 2 + lane / 16
                const int row = wm + i * 16 + (lane & 15);
                ldm4(af[i], A + swz(row, ks * 2 + (lane >> 4)));
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {   // B: two n8 tiles a load - lanes 0-15 the first, 16-31 the second
                const int row = wn + j * 16 + (lane & 7) + ((lane >> 4) << 3);
                ldm4(bf[j], B + swz(row, ks * 2 + ((lane >> 3) & 1)));
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) mma(acc[i][j], af[i], bf[j >> 1][(j & 1) * 2], bf[j >> 1][(j & 1) * 2 + 1]);
        }
    }
    asm volatile("cp.async.wait_group 0;\n");
    // c0, c1: row lane / 4, columns (lane % 4) * 2 and + 1; c2, c3: eight rows down
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = m0 + wm + i * 16 + (lane >> 2), c = n0 + wn + j * 8 + (lane & 3) * 2;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int rr = r + h * 8;
                if (rr >= m) continue;
                if (c < n) Y[(int64_t) rr * ldy + c] = alpha * acc[i][j][2 * h];
                if (c + 1 < n) Y[(int64_t) rr * ldy + c + 1] = alpha * acc[i][j][2 * h + 1];
            }
        }
    }
}

}  // namespace

// on a stream of the caller's (nsd's context has its own); `batch` products, their operands sx / sw / sy elements apart
// (W's by z / gq)
extern "C" int ns_hgemm_batch(cudaStream_t s, const void* W, int64_t ldw, int64_t sw, const void* X, int64_t ldx, int64_t sx, float* Y, int64_t ldy,
                              int64_t sy, int64_t m, int64_t n, int64_t k, float alpha, int64_t batch, int64_t gq) {
    NS_TRY
    if (m <= 0 || n <= 0 || batch <= 0) return 0;
    if (k % 8 != 0 || ldx % 8 != 0 || ldw % 8 != 0 || sx % 8 != 0 || sw % 8 != 0) return ns_fail("ns_hgemm: k, the row strides and the batch strides multiples of 8");
    constexpr int smem = 2 * STAGES * TILE * (int) sizeof(__half);   // 48 KiB
    const dim3 grid((unsigned) ((n + BN - 1) / BN), (unsigned) ((m + BM - 1) / BM), (unsigned) batch);
    hgemm_k<<<grid, THREADS, smem, s>>>((const __half*) X, (const __half*) W, Y, (int) m, (int) n, (int) k, ldx, ldw, ldy, alpha, sx, sw, sy,
                                        (int) (gq > 0 ? gq : 1));
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

extern "C" int ns_hgemm_ex(cudaStream_t s, const void* W, int64_t ldw, const void* X, int64_t ldx, float* Y, int64_t ldy, int64_t m, int64_t n, int64_t k,
                           float alpha) {
    NS_TRY
    if (m <= 0 || n <= 0) return 0;
    return ns_hgemm_batch(s, W, ldw, 0, X, ldx, 0, Y, ldy, 0, m, n, k, alpha, 1, 1);
    NS_CATCH
}

extern "C" int ns_hgemm(ns_gpu* g, const void* W, const void* X, float* Y, int64_t m, int64_t n, int64_t k) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    return ns_hgemm_ex(g->q, W, k, X, k, Y, n, m, n, k, 1.0f);
    NS_CATCH
}
