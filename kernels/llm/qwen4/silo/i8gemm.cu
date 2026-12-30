// i8gemm.cu: a prompt's dense products on the int8 tensor cores (mma m16n8k32 s8, int32 sums), every card of the build
// (sm_80 on). Y [t][n] (float32) = s_x[t] s_w[n] (sum_k W[n][k] Xhi[t][k] + sum_k W[n][k] Xlo[t][k] / 254).
//
// The weights: int8 codes a row with one FP32 scale (amax / 127), made from the matrix's half expansion. The activations:
// two int8 terms a value - hi = rint(x / s), lo = rint((x / s - hi) 254), s = amax / 127 over the token's row - so x is
// s (hi + lo / 254) to about 1 / 64,000 of the row's largest value (a single int8 term, Basalt's W8A8: 1 / 254, and
// 8-bit activations cost this model ~6% of perplexity). Two int8 products still run at twice the rate of the half GEMM
// with float32 sums it replaces on a GeForce card (int8 runs at 4x that rate).
//
// The tile structure is ns_hgemm's (kernels/ns/ns_hgemm.cu): a block 128 tokens x 128 weight rows, eight warps of 64 x 32,
// K in stages of 64 bytes through a three-stage cp.async pipeline, the rows' 16-byte chunks XOR-swizzled by row pair. A
// 16 x 32 int8 fragment is the bytes of a 16 x 16 half one, so the ldmatrix reads are the same; the two activation terms
// share each weight fragment.
#include "ns.h"
#include "ns_internal.hpp"
#include "silo.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int BM = 128, BN = 128, BK = 64, STAGES = 3, THREADS = 256;
constexpr int TILE = BM * BK;   // bytes of one operand's stage
constexpr int SMEM = 3 * STAGES * TILE;   // hi, lo, W: 72 KiB
constexpr int SMEM1 = 2 * STAGES * TILE;  // one term: hi, W: 48 KiB (two blocks an SM)
constexpr float LO = 254.0f;
constexpr int MIXP = BN + 4;   // the mix's gate rows in shared memory (floats; 16-byte rows, banks spread)
static_assert(BM * MIXP * 4 <= SMEM, "the mix's gates fit the stages");

__device__ __forceinline__ int swz(int row, int chunk) { return row * BK + ((chunk ^ ((row >> 1) & 3)) << 4); }

__device__ __forceinline__ void cp16(void* smem, const void* gmem, bool ok) {
    const uint32_t s = (uint32_t) __cvta_generic_to_shared(smem);
    const int n = ok ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(n));
}

__device__ __forceinline__ void ldm4(uint32_t (&r)[4], const void* smem) {
    const uint32_t s = (uint32_t) __cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}

__device__ __forceinline__ void mma(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <bool TWO, bool MIX>
__global__ void __launch_bounds__(THREADS, TWO ? 1 : 2) gemm_k(const int8_t* __restrict__ XH, const int8_t* __restrict__ XL, const float* __restrict__ sx,
                                                     const int8_t* __restrict__ W, const float* __restrict__ sw, float* __restrict__ Y, int m, int n,
                                                     int k, int64_t ldy, const float* __restrict__ nrm, float* __restrict__ mix, int C) {
    extern __shared__ __align__(128) int8_t sm[];
    int8_t* sh = sm;                       // [STAGES][BM][BK]
    int8_t* sl = sm + STAGES * TILE;
    int8_t* sb = sm + (TWO ? 2 : 1) * STAGES * TILE;   // [STAGES][BN][BK] (one term: after hi)
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int wm = (warp >> 2) * 64, wn = (warp & 3) * 32;
    const int nk = (k + BK - 1) / BK;

    auto load = [&](int st, int kt) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c = tid + i * THREADS, row = c >> 2, ch = c & 3;
            const int gk = kt * BK + ch * 16;
            const int ra = m0 + row, rb = n0 + row;
            const bool kin = gk < k;
            const int64_t oa = (int64_t) (ra < m ? ra : 0) * k + (kin ? gk : 0);
            cp16(sh + st * TILE + swz(row, ch), XH + oa, ra < m && kin);
            if (TWO) cp16(sl + st * TILE + swz(row, ch), XL + oa, ra < m && kin);
            cp16(sb + st * TILE + swz(row, ch), W + (int64_t) (rb < n ? rb : 0) * k + (kin ? gk : 0), rb < n && kin);
        }
    };

    int ah[4][4][4], al[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) ah[i][j][q] = al[i][j][q] = 0;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < nk) load(s, s);
        asm volatile("cp.async.commit_group;\n");
    }
    for (int kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(STAGES - 2));
        __syncthreads();
        if (kt + STAGES - 1 < nk) load((kt + STAGES - 1) % STAGES, kt + STAGES - 1);
        asm volatile("cp.async.commit_group;\n");
        const int8_t* H = sh + (kt % STAGES) * TILE;
        const int8_t* L = sl + (kt % STAGES) * TILE;
        const int8_t* B = sb + (kt % STAGES) * TILE;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {   // two k32 steps of the 64
            uint32_t bf[2][4];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int row = wn + j * 16 + (lane & 7) + ((lane >> 4) << 3);
                ldm4(bf[j], B + swz(row, ks * 2 + ((lane >> 3) & 1)));
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = wm + i * 16 + (lane & 15);
                uint32_t fh[4], fl[4];
                ldm4(fh, H + swz(row, ks * 2 + (lane >> 4)));
                if (TWO) ldm4(fl, L + swz(row, ks * 2 + (lane >> 4)));
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mma(ah[i][j], fh, bf[j >> 1][(j & 1) * 2], bf[j >> 1][(j & 1) * 2 + 1]);
                    if (TWO) mma(al[i][j], fl, bf[j >> 1][(j & 1) * 2], bf[j >> 1][(j & 1) * 2 + 1]);
                }
            }
        }
    }
    asm volatile("cp.async.wait_group 0;\n");
    if (MIX) __syncthreads();   // every warp done with the stages: the gates overlay them
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = m0 + wm + i * 16 + (lane >> 2), c = n0 + wn + j * 8 + (lane & 3) * 2;
            const float w0 = c < n ? sw[c] : 0.0f, w1 = c + 1 < n ? sw[c + 1] : 0.0f;
            if (MIX) {
                // a hyper-connection read's up product, its rows permuted (column c' 4 + g: stream g of feature c'): the
                // sigmoid gates to shared memory (the stages are done), the mix below
                float* gt = reinterpret_cast<float*>(sm);   // [BM][MIXP]
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int rl = wm + i * 16 + (lane >> 2) + h * 8, rr = m0 + rl;
                    const float sxr = rr < m ? sx[rr] : 0.0f;
                    const float v0 = ((float) ah[i][j][2 * h] + (float) al[i][j][2 * h] * (1.0f / LO)) * sxr * w0;
                    const float v1 = ((float) ah[i][j][2 * h + 1] + (float) al[i][j][2 * h + 1] * (1.0f / LO)) * sxr * w1;
                    *(float2*) (gt + rl * MIXP + (c - n0)) = make_float2(1.0f / (1.0f + __expf(-v0)), 1.0f / (1.0f + __expf(-v1)));
                }
                continue;
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int rr = r + h * 8;
                if (rr >= m) continue;
                const float s = sx[rr];
                const float v0 = ((float) ah[i][j][2 * h] + (float) al[i][j][2 * h] * (1.0f / LO)) * s * w0;
                const float v1 = ((float) ah[i][j][2 * h + 1] + (float) al[i][j][2 * h + 1] * (1.0f / LO)) * s * w1;
                if (c + 1 < n) *(float2*) (Y + (int64_t) rr * ldy + c) = make_float2(v0, v1);
                else if (c < n) Y[(int64_t) rr * ldy + c] = v0;
            }
        }
    }
    if (MIX) {
        // the block's 32 features x 4 streams of its 128 rows: mean of gate times the normed rows (coalesced along the
        // features)
        __syncthreads();
        const float* gt = reinterpret_cast<const float*>(sm);
        const int f0 = n0 / 4;
        for (int it = tid; it < BM * (BN / 4); it += THREADS) {
            const int rl = it / (BN / 4), f = it % (BN / 4), rr = m0 + rl;
            if (rr >= m) continue;
            const float4 gv = *(const float4*) (gt + rl * MIXP + f * 4);
            const float* nr = nrm + (int64_t) rr * n + f0 + f;
            mix[(int64_t) rr * C + f0 + f] = 0.25f * (gv.x * nr[0] + gv.y * nr[C] + gv.z * nr[2 * (int64_t) C] + gv.w * nr[3 * (int64_t) C]);
        }
    }
}

__device__ __forceinline__ float block_amax(float v) {
    __shared__ float red[32];
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        v = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.0f;
        for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    const float r = red[0];
    __syncthreads();
    return r;
}

// a block a row: x [rows][k] (float32 or half) to its two terms (LO2) or one, and the row's scale
template <typename T, bool TWO>
__global__ void rows_k(const T* __restrict__ x, int64_t k, int8_t* __restrict__ hi, int8_t* __restrict__ lo, float* __restrict__ sc, int pg = 0) {
    const int64_t r = blockIdx.x;
    // pg > 0: row r from row (r % pg) (rows / pg) + r / pg (a hyper-connection up matrix's streams interleaved)
    const T* xr = x + (pg > 0 ? (r % pg) * (gridDim.x / pg) + r / pg : r) * k;
    float a = 0.0f;
    for (int64_t c = threadIdx.x; c < k; c += blockDim.x) a = fmaxf(a, fabsf((float) xr[c]));
    a = block_amax(a);
    const float s = a / 127.0f, inv = a > 0.0f ? 127.0f / a : 0.0f;
    for (int64_t c = threadIdx.x; c < k; c += blockDim.x) {
        const float q = (float) xr[c] * inv;
        const float h = fminf(fmaxf(rintf(q), -127.0f), 127.0f);
        hi[r * k + c] = (int8_t) h;
        if (TWO) lo[r * k + c] = (int8_t) fminf(fmaxf(rintf((q - h) * LO), -127.0f), 127.0f);
    }
    if (threadIdx.x == 0) sc[r] = s;
}

// a hyper-connection read's rows in one pass (a block a token): x [G][C] (first x += o inj, the previous block's write,
// when o is given), each group's RMS norm with w, the normed rows to nrm and to rows_k's two int8 terms and scale
__global__ void __launch_bounds__(256) norm_q8_k(float* __restrict__ x, const float* __restrict__ o, const float* __restrict__ inj, const float* __restrict__ w,
                                                 int G, int C, float eps, float* __restrict__ nrm, int8_t* __restrict__ hi, int8_t* __restrict__ lo,
                                                 float* __restrict__ sc) {
    extern __shared__ float4 rw[];   // the row, G C / 4
    __shared__ float red[8][8], ginv[8];
    const int64_t r = blockIdx.x;
    const int C4 = C / 4, K4 = G * C4, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float4* xr = reinterpret_cast<float4*>(x + r * (int64_t) G * C);
    const float4* orow = o ? reinterpret_cast<const float4*>(o + r * (int64_t) C) : nullptr;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        if (g >= G) break;
        const float iw = o ? inj[r * G + g] : 0.0f;
        float s = 0.0f;
        for (int c = tid; c < C4; c += 256) {
            float4 v = xr[g * C4 + c];
            if (o) {
                const float4 a = orow[c];
                v.x += a.x * iw; v.y += a.y * iw; v.z += a.z * iw; v.w += a.w * iw;
                xr[g * C4 + c] = v;
            }
            rw[g * C4 + c] = v;
            s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        for (int d = 16; d; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
        if (lane == 0) red[warp][g] = s;
    }
    __syncthreads();
    if (tid < G) {
        float s = 0.0f;
        for (int i = 0; i < 8; ++i) s += red[i][tid];
        ginv[tid] = rsqrtf(s / (float) C + eps);
    }
    __syncthreads();
    float4* nr = reinterpret_cast<float4*>(nrm + r * (int64_t) G * C);
    float a = 0.0f;
    for (int i = tid; i < K4; i += 256) {
        const int g = i / C4;
        const float inv = ginv[g];
        float4 v = rw[i];
        const float4 wv = w ? reinterpret_cast<const float4*>(w)[i] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        v.x *= inv * wv.x; v.y *= inv * wv.y; v.z *= inv * wv.z; v.w *= inv * wv.w;
        rw[i] = v;
        nr[i] = v;
        a = fmaxf(a, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    a = block_amax(a);
    const float inv = a > 0.0f ? 127.0f / a : 0.0f;
    char4* h4 = reinterpret_cast<char4*>(hi + r * (int64_t) G * C);
    char4* l4 = reinterpret_cast<char4*>(lo + r * (int64_t) G * C);
    for (int i = tid; i < K4; i += 256) {
        const float4 v = rw[i];
        const float q[4] = {v.x * inv, v.y * inv, v.z * inv, v.w * inv};
        signed char hh[4], ll[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float h = fminf(fmaxf(rintf(q[j]), -127.0f), 127.0f);
            hh[j] = (signed char) h;
            ll[j] = (signed char) fminf(fmaxf(rintf((q[j] - h) * LO), -127.0f), 127.0f);
        }
        h4[i] = make_char4(hh[0], hh[1], hh[2], hh[3]);
        l4[i] = make_char4(ll[0], ll[1], ll[2], ll[3]);
    }
    if (tid == 0) sc[r] = a / 127.0f;
}

}  // namespace

extern "C" int ns_qw4s_i8_norm_rows(ns_gpu* g, float* x, const float* o, const float* inj, const float* w, int64_t rows, int64_t G, int64_t C, float eps,
                                    float* nrm, int8_t* hi, int8_t* lo, float* scale) {
    NS_TRY
    if (rows <= 0) return 0;
    if (G < 1 || G > 8 || C % 4 != 0 || G * C > 12288) return ns_fail("ns_qw4s_i8_norm_rows: 1 to 8 groups of a multiple of 4, 12,288 values a row at most");
    NS_CU(cudaSetDevice(g->dev));
    const int smem = (int) (G * C * 4);
    static int set[64] = {};
    if (smem > 48 * 1024 && set[g->dev & 63] < smem) {
        NS_CU(cudaFuncSetAttribute(norm_q8_k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        set[g->dev & 63] = smem;
    }
    norm_q8_k<<<(unsigned) rows, 256, smem, g->q>>>(x, o, inj, w, (int) G, (int) C, eps, nrm, hi, lo, scale);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

extern "C" int ns_qw4s_i8_rows(ns_gpu* g, const void* x, int half, int64_t rows, int64_t k, int8_t* hi, int8_t* lo, float* scale) {
    NS_TRY
    if (rows <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    if (half) rows_k<__half, true><<<(unsigned) rows, 256, 0, g->q>>>((const __half*) x, k, hi, lo, scale);
    else rows_k<float, true><<<(unsigned) rows, 256, 0, g->q>>>((const float*) x, k, hi, lo, scale);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

extern "C" int ns_qw4s_i8_weights(ns_gpu* g, const void* wh, int64_t rows, int64_t k, int8_t* w, float* scale) {
    NS_TRY
    if (rows <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    rows_k<__half, false><<<(unsigned) rows, 256, 0, g->q>>>((const __half*) wh, k, w, nullptr, scale);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

extern "C" int ns_qw4s_i8_gemm(ns_gpu* g, const int8_t* xh, const int8_t* xl, const float* sx, const int8_t* w, const float* sw, float* y, int64_t ldy,
                               int64_t m, int64_t n, int64_t k) {
    NS_TRY
    if (m <= 0 || n <= 0) return 0;
    if (k % 16 != 0) return ns_fail("ns_qw4s_i8_gemm: k a multiple of 16");
    NS_CU(cudaSetDevice(g->dev));
    const bool one = xl == nullptr;   // the activations' first term alone (Basalt's W8A8)
    const dim3 grid((unsigned) ((n + BN - 1) / BN), (unsigned) ((m + BM - 1) / BM));
    if (one) {
        static bool set1[64] = {};
        if (!set1[g->dev & 63]) {
            NS_CU(cudaFuncSetAttribute(gemm_k<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM1));
            set1[g->dev & 63] = true;
        }
        gemm_k<false, false><<<grid, THREADS, SMEM1, g->q>>>(xh, xl, sx, w, sw, y, (int) m, (int) n, (int) k, ldy, nullptr, nullptr, 0);
    } else {
        static bool set2[64] = {};
        if (!set2[g->dev & 63]) {
            NS_CU(cudaFuncSetAttribute(gemm_k<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
            set2[g->dev & 63] = true;
        }
        gemm_k<true, false><<<grid, THREADS, SMEM, g->q>>>(xh, xl, sx, w, sw, y, (int) m, (int) n, (int) k, ldy, nullptr, nullptr, 0);
    }
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

// a hyper-connection read's up matrix [G C][k] to int8 rows interleaved by stream (row c G + g: stream g of feature c), for
// i8_gemm_mix
extern "C" int ns_qw4s_i8_weights_hc(ns_gpu* g, const void* wh, int64_t rows, int64_t k, int64_t G, int8_t* w, float* scale) {
    NS_TRY
    if (rows <= 0) return 0;
    if (G <= 0 || rows % G) return ns_fail("ns_qw4s_i8_weights_hc: rows a multiple of G");
    NS_CU(cudaSetDevice(g->dev));
    rows_k<__half, false><<<(unsigned) rows, 256, 0, g->q>>>((const __half*) wh, k, w, nullptr, scale, (int) G);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

// mix [m][C] = the mean over the 4 streams g of sigmoid(Y [m][g C + c]) nrm [m][g C + c], Y = i8_gemm's product with the
// interleaved matrix (i8_weights_hc) - the up product and hc_mix in one, Y never written
extern "C" int ns_qw4s_i8_gemm_mix(ns_gpu* g, const int8_t* xh, const int8_t* xl, const float* sx, const int8_t* w, const float* sw, const float* nrm, float* mix,
                                   int64_t m, int64_t C, int64_t k) {
    NS_TRY
    if (m <= 0 || C <= 0) return 0;
    const int64_t n = 4 * C;
    if (k % 16 != 0 || n % BN != 0) return ns_fail("ns_qw4s_i8_gemm_mix: k a multiple of 16, 4 C of 128");
    NS_CU(cudaSetDevice(g->dev));
    const dim3 grid((unsigned) (n / BN), (unsigned) ((m + BM - 1) / BM));
    if (!xl) {
        static bool set1[64] = {};
        if (!set1[g->dev & 63]) {
            NS_CU(cudaFuncSetAttribute(gemm_k<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
            set1[g->dev & 63] = true;
        }
        gemm_k<false, true><<<grid, THREADS, SMEM, g->q>>>(xh, xl, sx, w, sw, nullptr, (int) m, (int) n, (int) k, 0, nrm, mix, (int) C);
    } else {
        static bool set2[64] = {};
        if (!set2[g->dev & 63]) {
            NS_CU(cudaFuncSetAttribute(gemm_k<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
            set2[g->dev & 63] = true;
        }
        gemm_k<true, true><<<grid, THREADS, SMEM, g->q>>>(xh, xl, sx, w, sw, nullptr, (int) m, (int) n, (int) k, 0, nrm, mix, (int) C);
    }
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}
