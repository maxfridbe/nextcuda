// pgemm.cu: the inkling2 silo's prompt products of the routed experts (silo.h: ns_ink2s_moe_prompt) - every expert's rows
// of a prompt chunk in one launch, its weights decoded from the repacked stack straight into XOR-swizzled shared memory
// as half (no expansion of each expert to a buffer, no product a launch an expert): a block a (64 output columns, 64 rows
// of one expert's run), four warps of 32 x 32, BK = 64 (2 repacked lines/step), ldmatrix.m8n8.x4/x2 + mma.sync m16n8k16
// (half in, float32 sums), vectorized uint4 loads/stores and PRMT+HADD2 0x6480 s8 -> half2 conversion.
#include "common.cuh"

using namespace ink2s;

namespace {

constexpr int BM = 64, BN = 64, BK = 64;

__device__ __forceinline__ int swz(int r, int c8) { return c8 ^ (r & 7); }

__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    const uint32_t a = (uint32_t) __cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* ptr) {
    const uint32_t a = (uint32_t) __cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}

// Direct UE4M3 -> __half (bit-exact: ue4m3h has exp in [-9, 5], half bias 15 -> exp+15 in [6, 20])
__device__ __forceinline__ __half ue4m3_half(uint32_t x) {
    if (x == 0 || x == 0x7F) return __ushort_as_half(0);
    const uint32_t e = (x >> 3) & 0xF, m = x & 7;
    if (e == 0) return __float2half_rn((float) m * (1.0f / 1024.0f));
    return __ushort_as_half((uint16_t) (((e + 7) << 10) | (m << 7)));
}

__device__ __forceinline__ int dec4_s8(uint32_t sel) {
    const uint32_t s = sel & 0x7777u;
    const uint32_t pos = __byte_perm(0x03020100u, 0x0C080604u, s);
    const uint32_t neg = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, s);
    return (int) __byte_perm(pos, neg, ((sel & 0x8888u) >> 1) | 0x3210u);
}

// 4 signed int8 in `q` -> two __half2 scaled by `dh` via PRMT + HADD2 (0x6400 bias - 1152.0 = 0xE480, bit-exact)
__device__ __forceinline__ void s8x4_to_h2(uint32_t q, __half2 dh, uint32_t& h0, uint32_t& h1) {
    const uint32_t u = q ^ 0x80808080u;
    const uint32_t p0 = __byte_perm(u, 0x64006400u, 0x5150u);
    const uint32_t p1 = __byte_perm(u, 0x64006400u, 0x5352u);
    const __half2 bias = __halves2half2(__ushort_as_half(0xE480), __ushort_as_half(0xE480));
    const __half2 r0 = __hmul2(__hadd2(*(__half2*) &p0, bias), dh);
    const __half2 r1 = __hmul2(__hadd2(*(__half2*) &p1, bias), dh);
    h0 = *(const uint32_t*) &r0;
    h1 = *(const uint32_t*) &r1;
}

// tiles: [expert, first row of x / y, rows] a tile
template <int TY>
__global__ void __launch_bounds__(128, 4) moe_prompt_k(const uint8_t* __restrict__ w, int64_t rows_total, int64_t N, int64_t K,
                                                       const __half* __restrict__ x, float* __restrict__ y, const int32_t* __restrict__ tiles) {
    __shared__ __align__(16) __half Xs[BM * BK];
    __shared__ __align__(16) __half Ws[BN * BK];
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
    const int g = lane >> 2, tq = lane & 3;
    const int ex = tiles[blockIdx.y * 3], r0 = tiles[blockIdx.y * 3 + 1], nr = tiles[blockIdx.y * 3 + 2];
    const int64_t n0 = (int64_t) blockIdx.x * BN;
    const int wm = (wi >> 1) * 32, wn = (wi & 1) * 32;
    const uint8_t* sc = w + align256(TY == 40 ? (size_t) (rows_total * K / 2) : (size_t) (rows_total * K));
    float acc[2][4][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.0f;
    const int64_t L = K / 32;
    const int wr = tid >> 1, lsub = tid & 1;
    const int64_t wrow = (int64_t) ex * N + n0 + wr;
    for (int64_t k0 = 0; k0 < K; k0 += BK) {
        __syncthreads();
        // activations tile: 64 rows x 64 halves = 512 uint4 (4 per thread)
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int i = tid + it * 128;
            const int rr = i >> 3, c8 = i & 7;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (rr < nr) v = __ldg((const uint4*) (x + (int64_t) (r0 + rr) * K + k0 + c8 * 8));
            *((uint4*) Xs + rr * 8 + swz(rr, c8)) = v;
        }
        // weights tile: 64 rows x 64 elems, 2 threads per row (each decodes one 32-value repacked line)
        {
            const int64_t l = (k0 >> 5) + lsub;
            if constexpr (TY == 40) {
                const uint4 c = __ldg((const uint4*) (w + wrow * (K >> 1) + l * 16));
                const uint16_t sb = __ldg((const uint16_t*) (sc + wrow * (K >> 4) + l * 2));
                const __half2 dh0 = __half2half2(ue4m3_half(sb & 0xFFu));
                const __half2 dh1 = __half2half2(ue4m3_half(sb >> 8));
                const uint32_t words[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const __half2 dh = s == 0 ? dh0 : dh1;
                    const uint32_t w0 = words[2 * s], w1 = words[2 * s + 1];
                    const uint32_t lo0 = (w0 & 0xFu) | (((w0 >> 8) & 0xFu) << 4) | (((w0 >> 16) & 0xFu) << 8) | (((w0 >> 24) & 0xFu) << 12);
                    const uint32_t lo1 = (w1 & 0xFu) | (((w1 >> 8) & 0xFu) << 4) | (((w1 >> 16) & 0xFu) << 8) | (((w1 >> 24) & 0xFu) << 12);
                    const uint32_t hi0 = ((w0 >> 4) & 0xFu) | (((w0 >> 12) & 0xFu) << 4) | (((w0 >> 20) & 0xFu) << 8) | (((w0 >> 28) & 0xFu) << 12);
                    const uint32_t hi1 = ((w1 >> 4) & 0xFu) | (((w1 >> 12) & 0xFu) << 4) | (((w1 >> 20) & 0xFu) << 8) | (((w1 >> 28) & 0xFu) << 12);
                    uint4 o0, o1;
                    s8x4_to_h2((uint32_t) dec4_s8(lo0), dh, o0.x, o0.y);
                    s8x4_to_h2((uint32_t) dec4_s8(lo1), dh, o0.z, o0.w);
                    s8x4_to_h2((uint32_t) dec4_s8(hi0), dh, o1.x, o1.y);
                    s8x4_to_h2((uint32_t) dec4_s8(hi1), dh, o1.z, o1.w);
                    const int base_c8 = lsub * 4 + s * 2;
                    *((uint4*) Ws + wr * 8 + swz(wr, base_c8)) = o0;
                    *((uint4*) Ws + wr * 8 + swz(wr, base_c8 + 1)) = o1;
                }
            } else {
                const uint4* qp = (const uint4*) (w + wrow * K + l * 32);
                const uint4 qa = __ldg(qp), qb = __ldg(qp + 1);
                const __half2 dh = __half2half2(__ushort_as_half(__ldg((const uint16_t*) sc + wrow * L + l)));
                // each 16-byte half-line is stored as [v0,v8,v1,v9 | v2,v10,v3,v11 | v4,v12,v5,v13 | v6,v14,v7,v15]
                uint4 o0, o1, o2, o3;
                s8x4_to_h2(__byte_perm(qa.x, qa.y, 0x6420u), dh, o0.x, o0.y);
                s8x4_to_h2(__byte_perm(qa.z, qa.w, 0x6420u), dh, o0.z, o0.w);
                s8x4_to_h2(__byte_perm(qa.x, qa.y, 0x7531u), dh, o1.x, o1.y);
                s8x4_to_h2(__byte_perm(qa.z, qa.w, 0x7531u), dh, o1.z, o1.w);
                s8x4_to_h2(__byte_perm(qb.x, qb.y, 0x6420u), dh, o2.x, o2.y);
                s8x4_to_h2(__byte_perm(qb.z, qb.w, 0x6420u), dh, o2.z, o2.w);
                s8x4_to_h2(__byte_perm(qb.x, qb.y, 0x7531u), dh, o3.x, o3.y);
                s8x4_to_h2(__byte_perm(qb.z, qb.w, 0x7531u), dh, o3.z, o3.w);
                const int base_c8 = lsub * 4;
                *((uint4*) Ws + wr * 8 + swz(wr, base_c8 + 0)) = o0;
                *((uint4*) Ws + wr * 8 + swz(wr, base_c8 + 1)) = o1;
                *((uint4*) Ws + wr * 8 + swz(wr, base_c8 + 2)) = o2;
                *((uint4*) Ws + wr * 8 + swz(wr, base_c8 + 3)) = o3;
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t a[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int r = wm + mt * 16 + (lane & 15);
                const int c8 = kk * 2 + (lane >> 4);
                ldmatrix_x4(a[mt][0], a[mt][1], a[mt][2], a[mt][3], (uint4*) Xs + r * 8 + swz(r, c8));
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int r = wn + nt * 8 + (lane & 7);
                const int c8 = kk * 2 + ((lane >> 3) & 1);
                uint32_t b0, b1;
                ldmatrix_x2(b0, b1, (uint4*) Ws + r * 8 + swz(r, c8));
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) mma16816(acc[mt][nt], a[mt][0], a[mt][1], a[mt][2], a[mt][3], b0, b1);
            }
        }
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int rr = wm + mt * 16 + g;
            const int64_t c = n0 + wn + nt * 8 + 2 * tq;
            if (rr < nr) *(float2*) (y + (int64_t) (r0 + rr) * N + c) = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
            if (rr + 8 < nr) *(float2*) (y + (int64_t) (r0 + rr + 8) * N + c) = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
        }
}

}  // namespace

extern "C" {

int ns_ink2s_moe_prompt_supported(int type, int64_t N, int64_t K) {
    return (type == 40 || type == 8) && N % BN == 0 && K % 64 == 0 ? 1 : 0;
}

int ns_ink2s_moe_prompt(ns_gpu* g, int type, const void* w, int64_t rows_total, int64_t N, int64_t K, const uint16_t* x, float* y, const int32_t* tiles,
                        int64_t ntiles) {
    NS_TRY
    if (!ns_ink2s_moe_prompt_supported(type, N, K)) return ns_fail("ns_ink2s_moe_prompt: Q8_0 / NVFP4, outputs of a multiple of 64, inputs of 64");
    if (ntiles <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    const dim3 grid((unsigned) (N / BN), (unsigned) ntiles);
    if (type == 40) moe_prompt_k<40><<<grid, 128, 0, g->q>>>((const uint8_t*) w, rows_total, N, K, (const __half*) x, y, tiles);
    else moe_prompt_k<8><<<grid, 128, 0, g->q>>>((const uint8_t*) w, rows_total, N, K, (const __half*) x, y, tiles);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

}  // extern "C"
