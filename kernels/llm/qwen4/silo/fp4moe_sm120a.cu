// fp4moe_sm120a.cu: the qwen4 silo's prompt-pass experts on the FP4 block-scaled tensor cores (silo.h).
//
// Origin: Basalt's prompt-path NVFP4 products (jesdga95/basalt @ 8973f6c, src/prefill/moe_fp4.cu, MIT, Copyright (c)
// the Basalt authors), whose MMA wrapper and tile structure follow Infernix's grouped NVFP4 GEMM (Ian Ranson and
// contributors, Apache-2.0, src/ops/offloaded_sparse_moe/cuda/wide_expert.cuh). Rewritten for this engine: one entry
// point for a layer's routed experts (the plan, the token rows' rounding, gate/up with the pack's tail-scaled SwiGLU, the
// SwiGLU rows' rounding, down scattered to the rows' outputs), the single-term activations only (no softcaps, GELU or
// clamp: Qwen4 has none), the NVFP4 blobs read in place through an address a expert (VRAM or mapped host memory).
//
// The shapes: a GEMM block is up to two 64-token tiles of one expert x 128 weight rows, eight warps (each a tile's 64
// tokens x 32 rows), a pipeline of four 128-value k stages in shared memory (cp.async), activation fragments through
// ldmatrix from bank-swizzled tiles, mma.sync m16n8k64 kind::mxf4nvf4 with a UE4M3 scale per 16 values on both sides.
// The token rows are rounded once (token planes) and gathered by the gate/up product; the SwiGLU rows are rounded into
// per-expert tiles. A row's result does not depend on what else shares its pass. Built for sm_120a (the "a" features:
// the FP4 MMA and the e2m1x2 conversion); on another card ns_qw4s_fp4_ok says 0 and the engine keeps its own kernels.
#include "ns.h"
#include "ns_internal.hpp"
#include "silo.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define QW4S_FP4 1
#else
#define QW4S_FP4 0
#endif

namespace {

constexpr int kTileTokens = 64;
constexpr int kRowsPerBlock = 128;
constexpr int kKTile = 128;                              // values a pipeline stage
constexpr int kStages = 4;
constexpr int kACodeBytes = kTileTokens * kKTile / 2;    // 4096
constexpr int kAScaleBytes = kTileTokens * kKTile / 16;  // 512
constexpr int kAStage = kACodeBytes + kAScaleBytes;      // 4608
[[maybe_unused]] constexpr int kBRowBytes = kKTile / 64 * 36;             // 72: a weight row's two NVFP4 blocks of a stage
constexpr int kBRowStride = 80;                          // 16-byte aligned, room for an 8-byte shift, no bank conflicts
constexpr int kBStage = kRowsPerBlock * kBRowStride;     // 10240
constexpr int kBlockTiles = 2;                           // 64-token tiles a GEMM block
constexpr int kSmem = kStages * (kBlockTiles * kAStage + kBStage);   // 77824
constexpr int kThreads = 256;

__host__ __device__ inline size_t al256(size_t n) { return (n + 255) / 256 * 256; }
inline int64_t tiles_of(int64_t R, int64_t n) { return (R + kTileTokens - 1) / kTileTokens + n; }
inline size_t a4_bytes(int64_t R, int64_t cols, int64_t n) { return (size_t) tiles_of(R, n) * (size_t) ((cols + kKTile - 1) / kKTile) * kAStage; }
inline size_t token_bytes(int64_t T, int64_t cols) { return (size_t) T * (size_t) (cols / 2 + cols / 16); }

// the scratch's parts, in order
struct Parts {
    size_t a4x, gsx, tile_off, blk_off, a4h, gsh, total;
};
Parts parts(int64_t T, int64_t R, int64_t n, int64_t d, int64_t ff) {
    Parts p{};
    size_t at = 0;
    p.a4x = at; at += al256(token_bytes(T, d));
    p.gsx = at; at += al256((size_t) T * 4);
    p.tile_off = at; at += al256((size_t) (n + 1) * 4);
    p.blk_off = at; at += al256((size_t) (n + 1) * 4);
    p.a4h = at; at += al256(a4_bytes(R, ff, n));
    p.gsh = at; at += al256((size_t) tiles_of(R, n) * kTileTokens * 4);
    p.total = at;
    return p;
}

#if QW4S_FP4
__device__ __forceinline__ uint32_t smem_addr(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

// c += A (16 tokens x 64 values, E2M1 with a UE4M3 scale a 16) * B (64 x 8 weight rows, the same format)
__device__ __forceinline__ void mma_fp4(float* c, const unsigned* a, unsigned b0, unsigned b1, unsigned sfa, unsigned sfb) {
    constexpr unsigned short kId = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(kId), "h"(kId), "r"(sfb), "h"(kId), "h"(kId));
}

__device__ __forceinline__ void cp_async8(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// the byte of a 64-byte tile row holding logical byte lb of row rr: the four 16-byte chunks rotate with the row, so the
// eight rows of an ldmatrix read different banks
__device__ __forceinline__ int swz(int rr, int lb) { return (((lb >> 4) ^ ((rr >> 1) & 3)) << 4) + (lb & 15); }
#endif

// ---- the plan: each expert's first tile and first GEMM block (one block of up to 1024 threads, inclusive scans)
__global__ void plan_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ tile_off, int32_t* __restrict__ blk_off) {
    __shared__ int32_t ts[1024], bs[1024];
    const int j = threadIdx.x;
    const int cnt = j < n ? bounds[j + 1] - bounds[j] : 0;
    ts[j] = (cnt + kTileTokens - 1) / kTileTokens;
    bs[j] = (cnt + kBlockTiles * kTileTokens - 1) / (kBlockTiles * kTileTokens);
    __syncthreads();
    for (int o = 1; o < (int) blockDim.x; o <<= 1) {
        const int32_t a = j >= o ? ts[j - o] : 0, b = j >= o ? bs[j - o] : 0;
        __syncthreads();
        ts[j] += a;
        bs[j] += b;
        __syncthreads();
    }
    if (j < n) {
        tile_off[j + 1] = ts[j];
        blk_off[j + 1] = bs[j];
    }
    if (j == 0) {
        tile_off[0] = 0;
        blk_off[0] = 0;
    }
}

// ---- rounding rows to FP4 (a warp a row): the row's scale g = amax / (6 x 448); a 16 values' UE4M3 scale of their
// amax / (6 g); codes round to nearest even on x / (scale g). A 16 values' 8 bytes hold value j in the low nibble of
// byte j and j + 8 in the high one (an NVFP4 weight block's layout). TOKENS: row r to the token planes (codes [rows][cols
// / 2], then scales [rows][cols / 16], gs[r]); else to its expert's tile (bounds, tile_off). NBL: 16-value blocks a lane.
template <int NBL, bool TOKENS>
__global__ void quantize_kernel(const float* __restrict__ x, const int32_t* __restrict__ bounds, const int32_t* __restrict__ tile_off, int n,
                                uint8_t* __restrict__ a4, float* __restrict__ gs, int cols, int64_t ld, int64_t rows) {
#if QW4S_FP4
    const int lane = threadIdx.x & 31;
    const int64_t r = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    int64_t pos = r, tile = 0;
    int rr = 0;
    if (!TOKENS) {
        int lo = 0, hi = n;   // the expert: the last j with bounds[j] <= r
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (bounds[mid] <= r) lo = mid; else hi = mid;
        }
        pos = (int64_t) tile_off[lo] * kTileTokens + (r - bounds[lo]);
        tile = pos / kTileTokens;
        rr = (int) (pos % kTileTokens);
    }
    const int nkt = (cols + kKTile - 1) / kKTile, nb = cols / 16;
    const float* xr = x + r * ld;
    float v[NBL][16];
    float bm[NBL];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = lane + 32 * i;
        float m = 0.0f;
        if (b < nb) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 t = reinterpret_cast<const float4*>(xr + 16 * b)[q];
                v[i][4 * q] = t.x; v[i][4 * q + 1] = t.y; v[i][4 * q + 2] = t.z; v[i][4 * q + 3] = t.w;
            }
#pragma unroll
            for (int j = 0; j < 16; ++j) m = fmaxf(m, fabsf(v[i][j]));
        }
        bm[i] = m;
        amax = fmaxf(amax, m);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float g = amax * (1.0f / (6.0f * 448.0f));
    if (lane == 0) gs[pos] = g;
    const float raw_inv_g = g > 0.0f ? 1.0f / g : 0.0f;
    const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
    uint8_t* tbase = a4 + tile * ((int64_t) nkt * kAStage);
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = lane + 32 * i;
        if (b >= nb) continue;
        const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(bm[i] * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
        const float sd_g = sd * g;
        const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
        const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
        uint32_t w[2] = {0, 0};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned short c;
            asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }" : "=h"(c) : "f"(v[i][j] * inv), "f"(v[i][j + 8] * inv));
            w[j >> 2] |= (uint32_t) (c & 0xff) << (8 * (j & 3));
        }
        if (TOKENS) {
            *(uint2*) (a4 + r * (cols / 2) + 8 * b) = make_uint2(w[0], w[1]);
            a4[rows * (cols / 2) + r * nb + b] = (uint8_t) sb;
            continue;
        }
        const int kt = b / 8, lb = (b % 8) * 8;
        uint8_t* ktp = tbase + (int64_t) kt * kAStage;
        *(uint2*) (ktp + rr * 64 + swz(rr, lb)) = make_uint2(w[0], w[1]);
        ktp[kACodeBytes + rr * 8 + (b % 8)] = (uint8_t) sb;
    }
#else
    __trap();
#endif
}

struct GemmArgs {
    const unsigned long long* blobs;   // expert j's blob
    size_t w_off;                      // its matrix inside the blob
    int w_cols, half;                  // the matrix's columns; SWIGLU: its gate rows (the up rows follow)
    const uint8_t* a4;                 // the tiles, or (GATHER) the token codes
    const uint8_t* a4s;                // GATHER: the token scales
    const float* gs;
    const int32_t* bounds;
    const int32_t* tile_off;
    const int32_t* ids;                // GATHER: row -> token
    const int32_t* blk_off;
    int n;
    float* dst;
    int64_t ld_dst;
    const int32_t* dst_ids;            // not SWIGLU: output row r to dst row dst_ids[r]
    size_t tail_off;                   // SWIGLU: the blob's {s_gate, s_up, s_down, -}
};

#if QW4S_FP4
// the weight row behind B tile row sr of block rb: 128 consecutive rows, or (SWIGLU) the block's 64 gate rows and the 64
// up rows of the same outputs
template <bool SWIGLU> __device__ __forceinline__ int64_t b_row(int rb, int sr, int half) {
    if (!SWIGLU) return (int64_t) rb * kRowsPerBlock + sr;
    return sr < 64 ? (int64_t) rb * 64 + sr : (int64_t) half + rb * 64 + (sr - 64);
}
// the first B tile row of a warp's n-tile r: with SWIGLU, tiles 0-1 the gate rows and 2-3 the up rows of the same outputs
template <bool SWIGLU> __device__ __forceinline__ int b_tile_row(int warp_n, int r) {
    if (!SWIGLU) return warp_n * 32 + r * 8;
    return r < 2 ? warp_n * 16 + r * 8 : 64 + warp_n * 16 + (r - 2) * 8;
}

// the pack's tail-scaled SwiGLU: silu(g s_gate) (u s_up) s_down
__device__ __forceinline__ float swiglu_tail(float g, float u, float4 s) {
    const float g1 = g * s.x, u1 = u * s.y;
    return s.z * (u1 * (g1 / (1.0f + __expf(-g1))));
}

// one pipeline stage: the block's activation tiles (runs of the tiled planes, or GATHER: each row's token codes, their
// 16-byte chunks swizzled as the quantizer places them, and its scales) and the block's weight rows
template <bool GATHER, bool SWIGLU>
__device__ __forceinline__ void load_stage(int stage, int kt, uint8_t* smem, const uint8_t* a_src, size_t tile_stride, int ntiles,
                                           const uint8_t* const* a_code, const int* a_dst, const uint8_t* a_scale, int s_dst,
                                           const uint8_t* w_src, size_t row_bytes, int rb, int half) {
    uint8_t* as = smem + stage * kBlockTiles * kAStage;
    uint8_t* bs = smem + kStages * kBlockTiles * kAStage + stage * kBStage;
    if (GATHER) {   // chunk i of a thread lies in tile i, its scale row in tile threadIdx.x / 64
#pragma unroll
        for (int i = 0; i < kBlockTiles * kTileTokens * 4 / kThreads; ++i)
            if (i < ntiles) cp_async16(as + a_dst[i], a_code[i] + (size_t) kt * 64);
        if ((int) threadIdx.x < ntiles * kTileTokens) cp_async8(as + s_dst, a_scale + (size_t) kt * 8);
    } else {
        for (int i = threadIdx.x; i < ntiles * (kAStage / 16); i += kThreads) {
            const int t = i / (kAStage / 16), c = i % (kAStage / 16);
            cp_async16(as + t * kAStage + 16 * c, a_src + t * tile_stride + (size_t) kt * kAStage + 16 * c);
        }
    }
    // 2 threads a 72-byte weight row, shifted by 8 bytes in shared memory when the source is 8 mod 16
    const int row = (int) threadIdx.x >> 1, part = (int) threadIdx.x & 1;
    const uint8_t* src = w_src + (size_t) b_row<SWIGLU>(rb, row, half) * row_bytes + (size_t) kt * kBRowBytes;
    const int odd = (int) (((uintptr_t) src >> 3) & 1u);
    uint8_t* dst = bs + row * kBRowStride;
    if (!odd) {
        if (part == 0) {
            cp_async16(dst + 0, src + 0);
            cp_async16(dst + 16, src + 16);
            cp_async16(dst + 32, src + 32);
        } else {
            cp_async16(dst + 48, src + 48);
            cp_async8(dst + 64, src + 64);
        }
    } else {
        if (part == 0) {
            cp_async8(dst + 8, src + 0);
            cp_async16(dst + 16, src + 8);
            cp_async16(dst + 32, src + 24);
        } else {
            cp_async16(dst + 48, src + 40);
            cp_async16(dst + 64, src + 56);
        }
    }
}
#endif

// A layer's experts in one launch: block (x, y) is weight-row block x of the layer's GEMM block y (its expert the last j
// with blk_off[j] <= y), up to two 64-token tiles x 128 weight rows. GATHER: a row's activations are its token's (the
// token planes, row -> token from ids); SWIGLU: the outputs leave as the tail-scaled SwiGLU of each gate/up pair, at the
// row's own index; else each row to dst_ids[row].
template <bool GATHER, bool SWIGLU>
__global__ __launch_bounds__(kThreads, 1) void gemm_kernel(const GemmArgs a) {
#if QW4S_FP4
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ int32_t tok_s[kBlockTiles * kTileTokens];
    const int y = blockIdx.y, rb = blockIdx.x;
    if (y >= a.blk_off[a.n]) return;
    int lo = 0, hi = a.n;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (a.blk_off[mid] <= y) lo = mid; else hi = mid;
    }
    const int j = lo, tp = y - a.blk_off[lo];
    const int cnt = a.bounds[j + 1] - a.bounds[j];
    const int first = tp * kBlockTiles * kTileTokens;
    if (first >= cnt) return;
    const int ntiles = first + kTileTokens < cnt ? 2 : 1;
    const int nkt = (a.w_cols + kKTile - 1) / kKTile;
    const size_t row_bytes = (size_t) (a.w_cols / 64) * 36;
    const size_t tile_stride = (size_t) nkt * kAStage;
    const uint8_t* blob = (const uint8_t*) a.blobs[j];
    const uint8_t* w_src = blob + a.w_off;
    const int64_t tile0 = GATHER ? 0 : a.tile_off[j] + kBlockTiles * tp;
    const uint8_t* a_src = GATHER ? nullptr : a.a4 + tile0 * (int64_t) tile_stride;
    const int64_t brow0 = a.bounds[j] + first;
    const uint8_t* a_code[kBlockTiles * kTileTokens * 4 / kThreads] = {};
    int a_dst[kBlockTiles * kTileTokens * 4 / kThreads] = {};
    const uint8_t* a_scale = nullptr;
    int s_dst = 0;
    if (GATHER) {
        // a padded row reads the block's first token: its outputs are never stored
        if (threadIdx.x < kBlockTiles * kTileTokens) tok_s[threadIdx.x] = a.ids[brow0 + (first + (int) threadIdx.x < cnt ? (int) threadIdx.x : 0)];
        __syncthreads();
#pragma unroll
        for (int i = 0; i < kBlockTiles * kTileTokens * 4 / kThreads; ++i) {
            const int c = (int) threadIdx.x + i * kThreads, r = c >> 2, q = c & 3, rr = r % kTileTokens;
            a_code[i] = a.a4 + (size_t) tok_s[r] * (size_t) (a.w_cols / 2) + 16 * q;
            a_dst[i] = (r / kTileTokens) * kAStage + rr * 64 + ((q ^ ((rr >> 1) & 3)) << 4);
        }
        if (threadIdx.x < kBlockTiles * kTileTokens) {
            const int r = threadIdx.x;
            a_scale = a.a4s + (size_t) tok_s[r] * (size_t) (a.w_cols / 16);
            s_dst = (r / kTileTokens) * kAStage + kACodeBytes + (r % kTileTokens) * 8;
        }
    }

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;   // a tile x four row quarters
    const bool live = warp_m < ntiles;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);

    float acc[4][4][4] = {};
#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        if (s < nkt) load_stage<GATHER, SWIGLU>(s, s, smem, a_src, tile_stride, ntiles, a_code, a_dst, a_scale, s_dst, w_src, row_bytes, rb, a.half);
        cp_commit();
    }
    for (int kt = 0; kt < nkt; ++kt) {
        cp_wait<kStages - 2>();
        __syncthreads();
        if (kt + kStages - 1 < nkt)
            load_stage<GATHER, SWIGLU>((kt + kStages - 1) % kStages, kt + kStages - 1, smem, a_src, tile_stride, ntiles, a_code, a_dst, a_scale, s_dst,
                                       w_src, row_bytes, rb, a.half);
        cp_commit();
        if (!live) continue;
        const int stage = kt % kStages;
        const uint8_t* as = smem + stage * kBlockTiles * kAStage + warp_m * kAStage;
        const uint8_t* bs = smem + kStages * kBlockTiles * kAStage + stage * kBStage;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            if (s == 1 && kt == nkt - 1 && (a.w_cols & (kKTile - 1))) break;   // a half last k-tile
            unsigned b0[4], b1[4], sb[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int sr = b_tile_row<SWIGLU>(warp_n, r) + group;
                const int odd = (int) (((uintptr_t) (w_src + (size_t) b_row<SWIGLU>(rb, sr, a.half) * row_bytes + (size_t) kt * kBRowBytes) >> 3) & 1u);
                const uint8_t* p = bs + sr * kBRowStride + (odd << 3) + s * 36;
                b0[r] = *(const uint32_t*) (p + 4 + 4 * tig);
                b1[r] = *(const uint32_t*) (p + 20 + 4 * tig);
                // the scale bytes: bit 7 ignored, 0x7F (NaN to the hardware) as 0
                const unsigned v = *(const uint32_t*) p & 0x7f7f7f7fu;
                sb[r] = v & ~__vcmpeq4(v, 0x7f7f7f7fu);
            }
            unsigned af[4][4], asc[4];
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int row = mt * 16 + a_row;
                ldmatrix_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3], smem_addr(as + row * 64 + swz(row, s * 32 + a_col)));
                asc[mt] = *(const uint32_t*) (as + kACodeBytes + (mt * 16 + sfa_row) * 8 + 4 * s);
            }
#pragma unroll
            for (int mt = 0; mt < 4; ++mt)
#pragma unroll
                for (int r = 0; r < 4; ++r) mma_fp4(acc[mt][r], af[mt], b0[r], b1[r], asc[mt], sb[r]);
        }
    }
    cp_wait<0>();
    if (!live) return;

    const int tl = kBlockTiles * tp + warp_m;   // this warp's tile inside the expert
    const int64_t tile = tile0 + warp_m;
    const int64_t row0 = a.bounds[j] + (int64_t) tl * kTileTokens;
    const float4 tail = SWIGLU ? *(const float4*) (blob + a.tail_off) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = mt * 16 + group + 8 * h;
            if (tl * kTileTokens + t >= cnt) continue;
            const float g = GATHER ? a.gs[tok_s[warp_m * kTileTokens + t]] : a.gs[tile * kTileTokens + t];
            if (SWIGLU) {
                float* out = a.dst + (row0 + t) * a.ld_dst + rb * 64 + warp_n * 16 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 2; ++r)
                    *(float2*) (out + 8 * r) = make_float2(swiglu_tail(acc[mt][r][2 * h] * g, acc[mt][r + 2][2 * h] * g, tail),
                                                           swiglu_tail(acc[mt][r][2 * h + 1] * g, acc[mt][r + 2][2 * h + 1] * g, tail));
            } else {
                const int64_t orow = a.dst_ids ? a.dst_ids[row0 + t] : row0 + t;
                float* out = a.dst + orow * a.ld_dst + rb * kRowsPerBlock + warp_n * 32 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 4; ++r) *(float2*) (out + 8 * r) = make_float2(acc[mt][r][2 * h] * g, acc[mt][r][2 * h + 1] * g);
            }
        }
#else
    __trap();
#endif
}

// the shared-memory opt-in, once a device and kernel
template <bool GATHER, bool SWIGLU> int launch(ns_gpu* g, const GemmArgs& a, dim3 grid) {
    static std::atomic<bool> set[64];
    if (g->dev < 0 || g->dev >= 64) return ns_fail("ns_qw4s_fp4_moe: device ordinal out of range");
    if (!set[g->dev].load(std::memory_order_acquire)) {
        NS_CU(cudaFuncSetAttribute(gemm_kernel<GATHER, SWIGLU>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
        set[g->dev].store(true, std::memory_order_release);
    }
    gemm_kernel<GATHER, SWIGLU><<<grid, kThreads, kSmem, g->q>>>(a);
    NS_LAUNCH_CHECK();
    return 0;
}

template <bool TOKENS>
int quantize(ns_gpu* g, const float* x, const int32_t* bounds, const int32_t* tile_off, int n, void* a4, float* gs, int64_t cols, int64_t ld, int64_t rows) {
    if (rows <= 0) return 0;
    const unsigned grid = (unsigned) ((rows + 7) / 8);
    uint8_t* q = (uint8_t*) a4;
    switch (cols) {
    case 512: quantize_kernel<1, TOKENS><<<grid, 256, 0, g->q>>>(x, bounds, tile_off, n, q, gs, (int) cols, ld, rows); break;
    case 1024: quantize_kernel<2, TOKENS><<<grid, 256, 0, g->q>>>(x, bounds, tile_off, n, q, gs, (int) cols, ld, rows); break;
    case 2048: quantize_kernel<4, TOKENS><<<grid, 256, 0, g->q>>>(x, bounds, tile_off, n, q, gs, (int) cols, ld, rows); break;
    case 3072: quantize_kernel<6, TOKENS><<<grid, 256, 0, g->q>>>(x, bounds, tile_off, n, q, gs, (int) cols, ld, rows); break;
    case 4096: quantize_kernel<8, TOKENS><<<grid, 256, 0, g->q>>>(x, bounds, tile_off, n, q, gs, (int) cols, ld, rows); break;
    default: return ns_fail("ns_qw4s_fp4_moe: rows of 512, 1024, 2048, 3072 or 4096 values");
    }
    NS_LAUNCH_CHECK();
    return 0;
}

}  // namespace

extern "C" int ns_qw4s_fp4_ok(ns_gpu* g) {
    int major = 0, minor = 0;
    if (cudaSetDevice(g->dev) != cudaSuccess) return 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, g->dev) != cudaSuccess) return 0;
    if (cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, g->dev) != cudaSuccess) return 0;
    if (major != 12) return 0;
    // the kernel's code for this card: sm_120a's (an sm_86 build of it only traps)
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, gemm_kernel<true, true>) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    return fa.binaryVersion >= 120 ? 1 : 0;
}

extern "C" size_t ns_qw4s_fp4_scratch(int64_t T, int64_t R, int64_t n, int64_t d, int64_t ff) { return parts(T, R, n, d, ff).total; }

extern "C" int ns_qw4s_fp4_moe(ns_gpu* g, const uint64_t* blobs, const int32_t* bounds, const int32_t* tok, const int32_t* slot, int64_t n, int64_t R,
                               const float* x, int64_t T, int64_t d, int64_t ff, size_t down_off, size_t tail_off, void* scratch, float* act, float* eo) {
    NS_TRY
    if (n < 1 || n > 1024 || R < 1 || T < 1) return ns_fail("ns_qw4s_fp4_moe: 1..1024 experts, rows and tokens");
    if (d % 512 || ff % 512) return ns_fail("ns_qw4s_fp4_moe: widths of a multiple of 512");
    NS_CU(cudaSetDevice(g->dev));
    const Parts p = parts(T, R, n, d, ff);
    uint8_t* s = (uint8_t*) scratch;
    uint8_t* a4x = s + p.a4x;
    float* gsx = (float*) (s + p.gsx);
    int32_t* tile_off = (int32_t*) (s + p.tile_off);
    int32_t* blk_off = (int32_t*) (s + p.blk_off);
    uint8_t* a4h = s + p.a4h;
    float* gsh = (float*) (s + p.gsh);
    plan_kernel<<<1, (unsigned) ((n + 31) / 32 * 32), 0, g->q>>>(bounds, (int) n, tile_off, blk_off);
    NS_LAUNCH_CHECK();
    if (int r = quantize<true>(g, x, nullptr, nullptr, 0, a4x, gsx, d, d, T)) return r;
    // the grid covers the most blocks the plan can give; the blocks past the layer's last return at once
    const unsigned blocks = (unsigned) ((R + kBlockTiles * kTileTokens - 1) / (kBlockTiles * kTileTokens) + n);
    GemmArgs gu{};
    gu.blobs = (const unsigned long long*) blobs;
    gu.w_off = 0;
    gu.w_cols = (int) d;
    gu.half = (int) ff;
    gu.a4 = a4x;
    gu.a4s = a4x + (size_t) T * (size_t) (d / 2);
    gu.gs = gsx;
    gu.bounds = bounds;
    gu.tile_off = tile_off;
    gu.ids = tok;
    gu.blk_off = blk_off;
    gu.n = (int) n;
    gu.dst = act;
    gu.ld_dst = ff;
    gu.tail_off = tail_off;
    if (int r = launch<true, true>(g, gu, dim3((unsigned) (2 * ff / kRowsPerBlock), blocks, 1))) return r;
    if (int r = quantize<false>(g, act, bounds, tile_off, (int) n, a4h, gsh, ff, ff, R)) return r;
    GemmArgs dn{};
    dn.blobs = gu.blobs;
    dn.w_off = down_off;
    dn.w_cols = (int) ff;
    dn.half = (int) (d / 2);
    dn.a4 = a4h;
    dn.gs = gsh;
    dn.bounds = bounds;
    dn.tile_off = tile_off;
    dn.blk_off = blk_off;
    dn.n = (int) n;
    dn.dst = eo;
    dn.ld_dst = d;
    dn.dst_ids = slot;
    return launch<false, false>(g, dn, dim3((unsigned) (d / kRowsPerBlock), blocks, 1));
    NS_CATCH
}
