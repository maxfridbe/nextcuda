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

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <unordered_map>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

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
    size_t a4x, gsx, tile_off, blk_off, blk_gate, a4h, gsh, total;
};
Parts parts(int64_t T, int64_t R, int64_t n, int64_t d, int64_t ff) {
    Parts p{};
    size_t at = 0;
    p.a4x = at; at += al256(token_bytes(T, d));
    p.gsx = at; at += al256((size_t) T * 4);
    p.tile_off = at; at += al256((size_t) (n + 1) * 4);
    p.blk_off = at; at += al256((size_t) (n + 1) * 4);
    p.blk_gate = at; at += al256((size_t) (n + 1) * 4);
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


// ---- Basalt's TMA expert products (jesdga95/basalt, src/prefill/moe_fp4.cu, namespace tma; MIT, after Infernix's grouped
// NVFP4 GEMM, Apache-2.0): a persistent grid, a producer warp bringing each stage's weight rows in by TMA (a tensor map an
// expert) and its token rows by cp.async, the consumers' block-scaled FP4 MMAs; the gate/up blocks three 64-token tiles
// wide. Changed here: the gate/up rows leave as this engine's f32 SwiGLU rows, the down's at their pair's slot.
namespace tma {

constexpr int kMaxBatch = 128;

constexpr int kStep = 256;                      // K values a stage
constexpr int kStepBytes = kStep / 64 * 36;     // a weight row's four blocks of one stage
constexpr int kStages = 2;

constexpr int kGateTiles = 3;   // 64-token tiles a gate/up block (the down keeps two)

template <bool GATE> struct Shape {
    static constexpr int bt = GATE ? kGateTiles : 2;   // 64-token tiles a block
    static constexpr int kCols = bt * kTileTokens;     // tokens a block
    static constexpr int kAStageBytes = 2 * bt * kAStage;   // [k-tile of the stage][token tile][4608]
    static constexpr int features = GATE ? 64 : 128;   // weight rows per branch
    static constexpr int branches = GATE ? 2 : 1;
    static constexpr int row_warps = GATE ? 2 : 4, token_warps = GATE ? kGateTiles * 2 : 2;
    static constexpr int warps = row_warps * token_warps, threads = (warps + 1) * 32;
    static constexpr int warp_cols = kCols / token_warps, warp_feat = features / row_warps;
    static constexpr int mt = warp_cols / 16, nt = warp_feat / 8;
    static constexpr int b_bytes = branches * features * kStepBytes;
    // GATE: the stage's token scales [token][16] (one 16-byte read a row), after the weights
    static constexpr int s_bytes = GATE ? kCols * 16 : 0;
    static constexpr int stage = kAStageBytes + b_bytes + s_bytes;
    static constexpr int epi_stride = warp_feat + 4;
    static constexpr int epi = GATE ? 0 : 16 * epi_stride * warps * (int) sizeof(float);
    static constexpr int smem = kStages * stage + epi + 2 * kStages * 8;
};

// The maps as kernel-argument bytes at the 64-byte boundary the hardware needs: CUtensorMap's own alignment is stricter
// than a by-value argument can carry on every host compiler (MSVC)
struct alignas(64) MapBytes {
    unsigned long long w[16];
};
static_assert(sizeof(MapBytes) == sizeof(CUtensorMap), "a map argument is the descriptor's size");

struct Maps {
    MapBytes w[kMaxBatch];
};
static_assert(sizeof(CUtensorMap) == 16 * sizeof(unsigned long long), "a map slot is the descriptor's size");

struct Args {
    const uint8_t* blob[kMaxBatch];
    int n, rows, half, k;
    const uint8_t* a4;      // GATE: token codes; down: tiled H planes
    const uint8_t* a4s;     // GATE: token scales
    const float* gs;
    const int32_t* bounds;
    const int32_t* tile_off;
    const int32_t* blk_off;     // the down's two-tile blocks
    const int32_t* blk_gate;    // the gate/up's blocks of kGateTiles tiles
    const int32_t* ids;
    float* h;                 // GATE: the SwiGLU rows [row][ld] (f32: this engine's down quantizer reads them)
    float* dm;                // down: the outputs, row r at slot[r] (wk: summed into dm's row ids[r], times wk[slot[r]])
    const int32_t* slot;
    const float* wk;          // down: the rows' routing weights by slot, or null
    int64_t ld;
    size_t tail_off;
};

#if QW4S_FP4
__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_addr(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t phase) {
    asm volatile("{\n.reg .pred done;\nwait_loop_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
                 "@done bra wait_done_%=;\nbra wait_loop_%=;\nwait_done_%=:\n}\n"
                 :
                 : "r"(smem_addr(b)), "r"(phase), "r"(0x989680u)
                 : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_addr(b)) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_addr(b)), "r"(bytes) : "memory");
}
// the barrier's arrival once every cp.async this thread issued has landed
__device__ __forceinline__ void cp_arrive(uint64_t* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_addr(b)) : "memory");
}
__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :
                 : "r"(smem_addr(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_addr(bar))
                 : "memory");
}

// A stage's generic-proxy reads ordered before its async-proxy refill
__device__ __forceinline__ void fence_reads() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

#endif

template <bool GATE>
__global__ __launch_bounds__(Shape<GATE>::threads, 1) void kernel(const __grid_constant__ Maps maps,
                                                                  const __grid_constant__ Args a) {
#if QW4S_FP4
    using S = Shape<GATE>;
    const int row_tiles = a.rows / S::features;
    const int32_t* const bo = GATE ? a.blk_gate : a.blk_off;
    const int b0 = bo[0];
    const int tasks = (bo[a.n] - b0) * row_tiles;
    if ((int) blockIdx.x >= tasks) return;
    extern __shared__ __align__(1024) uint8_t smem[];
    uint64_t* full = reinterpret_cast<uint64_t*>(smem + kStages * S::stage + S::epi);
    uint64_t* empty = full + kStages;
    const int steps = a.k / kStep;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < kStages; ++s) {
            mbar_init(full + s, 33);   // the producer's 32 cp.async arrivals and the TMA bytes' arrival
            mbar_init(empty + s, S::warps);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // task -> expert j, its block tp, the row tile rb (row tiles of one block run together: they share its activations)
    auto job = [&](int task, int& j, int& tp, int& rb) {
        const int y = b0 + task / row_tiles;
        rb = task % row_tiles;
        int lo = 0, hi = a.n;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (bo[mid] <= y) lo = mid; else hi = mid;
        }
        j = lo;
        tp = y - bo[lo];
    };
    const size_t tile_stride = (size_t) (a.k / kKTile) * kAStage;

    if (warp == 0) {   // producer
        int step = 0;
        for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
            int j, tp, rb;
            job(task, j, tp, rb);
            const int row0 = a.bounds[j], cnt = a.bounds[j + 1] - row0, first = tp * S::kCols;
            const int ntiles = min(S::bt, (cnt - first + kTileTokens - 1) / kTileTokens);
            const CUtensorMap* wm = reinterpret_cast<const CUtensorMap*>(&maps.w[j]);
            const uint8_t* code[S::bt * 2] = {};
            const uint8_t* scale[S::bt * 2] = {};
            const uint8_t* a_src = nullptr;
            if constexpr (GATE) {
#pragma unroll
                for (int i = 0; i < S::bt * 2; ++i) {
                    const int r = lane + 32 * i;
                    // a padded row reads the block's first token: its outputs are never stored
                    const int tok = a.ids[row0 + first + (first + r < cnt ? r : 0)];
                    code[i] = a.a4 + (size_t) tok * (size_t) (a.k / 2);
                    scale[i] = a.a4s + (size_t) tok * (size_t) (a.k / 16);
                }
            } else {
                a_src = a.a4 + (size_t) (a.tile_off[j] + S::bt * tp) * tile_stride;
            }
            for (int kt = 0; kt < steps; ++kt, ++step) {
                const int stage = step % kStages;
                mbar_wait(empty + stage, ((step / kStages) & 1) ^ 1);
                uint8_t* as = smem + stage * S::stage;
                uint8_t* bs = as + S::kAStageBytes;
                if (lane == 0) {
                    mbar_expect_tx(full + stage, S::b_bytes);
#pragma unroll
                    for (int b = 0; b < S::branches; ++b)
                        tma_load_2d(bs + b * S::features * kStepBytes, wm, kt * kStepBytes,
                                    (b ? a.half : 0) + rb * S::features, full + stage);
                }
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int ka = 2 * kt + u;
                    if constexpr (GATE) {
#pragma unroll
                        for (int i = 0; i < S::bt * 2; ++i) {
                            const int r = lane + 32 * i;
                            if (r >= ntiles * kTileTokens) continue;
                            const int q = r % kTileTokens;
                            uint8_t* dst = as + (u * S::bt + r / kTileTokens) * kAStage;
#pragma unroll
                            for (int c = 0; c < 4; ++c)
                                cp_async16(dst + q * 64 + ((c ^ ((q >> 1) & 3)) << 4), code[i] + (size_t) ka * 64 + 16 * c);
                            if (u == 0) cp_async16(bs + S::b_bytes + r * 16, scale[i] + (size_t) kt * 16);
                        }
                    } else {
                        for (int c = lane; c < ntiles * (kAStage / 16); c += 32) {
                            const int tt = c / (kAStage / 16), off = c % (kAStage / 16);
                            cp_async16(as + (u * S::bt + tt) * kAStage + 16 * off,
                                       a_src + tt * tile_stride + (size_t) ka * kAStage + 16 * off);
                        }
                    }
                }
                cp_arrive(full + stage);
            }
        }
        return;
    }

    // consumers
    const int cw = warp - 1, warp_m = cw / S::row_warps, warp_n = cw % S::row_warps;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
    const int col_begin = warp_m * S::warp_cols;
    int step = 0;
    for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
        int j, tp, rb;
        job(task, j, tp, rb);
        const int row0 = a.bounds[j], cnt = a.bounds[j + 1] - row0, first = tp * S::kCols;
        const int columns = min(S::kCols, cnt - first);
        float acc[S::mt][S::branches][S::nt][4] = {};
        for (int kt = 0; kt < steps; ++kt, ++step) {
            const int stage = step % kStages;
            mbar_wait(full + stage, (step / kStages) & 1);
            if (col_begin < columns) {
                const uint8_t* as0 = smem + stage * S::stage;
                const uint8_t* bs = as0 + S::kAStageBytes;
#pragma unroll
                for (int hh = 0; hh < kStep / 64; ++hh) {
                    const int u = hh >> 1, s = hh & 1;
                    unsigned af[S::mt][4], asc[S::mt];
#pragma unroll
                    for (int m = 0; m < S::mt; ++m) {
                        const int base = col_begin + m * 16;
                        if (base >= columns) continue;
                        const uint8_t* as = as0 + (u * S::bt + base / kTileTokens) * kAStage;
                        const int q0 = base % kTileTokens, row = q0 + a_row;
                        ldmatrix_x4(af[m][0], af[m][1], af[m][2], af[m][3], smem_addr(as + row * 64 + swz(row, s * 32 + a_col)));
                        if constexpr (GATE) asc[m] = *(const uint32_t*) (bs + S::b_bytes + (base + sfa_row) * 16 + u * 8 + 4 * s);
                        else asc[m] = *(const uint32_t*) (as + kACodeBytes + (q0 + sfa_row) * 8 + 4 * s);
                    }
#pragma unroll
                    for (int b = 0; b < S::branches; ++b)
#pragma unroll
                        for (int n = 0; n < S::nt; ++n) {
                            const uint8_t* p = bs + (b * S::features + warp_n * S::warp_feat + n * 8 + group) * kStepBytes + hh * 36;
                            const unsigned w0 = *(const uint32_t*) (p + 4 + 4 * tig);
                            const unsigned w1 = *(const uint32_t*) (p + 20 + 4 * tig);
                            // scale bytes: bit 7 ignored, 0x7F (NaN in hardware) as 0
                            const unsigned v = *(const uint32_t*) p & 0x7f7f7f7fu;
                            const unsigned sb = v & ~__vcmpeq4(v, 0x7f7f7f7fu);
#pragma unroll
                            for (int m = 0; m < S::mt; ++m)
                                if (col_begin + m * 16 < columns) mma_fp4(acc[m][b][n], af[m], w0, w1, asc[m], sb);
                        }
                }
            }
            fence_reads();
            __syncwarp();
            if (lane == 0) mbar_arrive(empty + stage);
        }
        if (col_begin >= columns) continue;
        if constexpr (GATE) {
            const float4 tail = *(const float4*) (a.blob[j] + a.tail_off);
#pragma unroll
            for (int m = 0; m < S::mt; ++m)
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int col = col_begin + m * 16 + group + 8 * p;
                    if (col >= columns) continue;
                    const int64_t row = row0 + first + col;
                    const float g = a.gs[a.ids[row]];
                    float* out = a.h + row * a.ld + rb * S::features + warp_n * S::warp_feat + 2 * tig;
#pragma unroll
                    for (int n = 0; n < S::nt; ++n) {
                        const float v0 = swiglu_tail(acc[m][0][n][2 * p] * g, acc[m][1][n][2 * p] * g, tail);
                        const float v1 = swiglu_tail(acc[m][0][n][2 * p + 1] * g, acc[m][1][n][2 * p + 1] * g, tail);
                        *reinterpret_cast<float2*>(out + 8 * n) = make_float2(v0, v1);
                    }
                }
        } else {
            // one warp stages 16 tokens at a time and stores whole 16-byte runs of each output row
            float* tile = reinterpret_cast<float*>(smem + kStages * S::stage) + cw * 16 * S::epi_stride;
            const int64_t tile0 = (int64_t) a.tile_off[j] + S::bt * tp;
#pragma unroll
            for (int m = 0; m < S::mt; ++m) {
                const int base = col_begin + m * 16;
                if (base >= columns) break;
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int fc = group + 8 * p, col = base + fc;
                    const float g = col < columns ? a.gs[(tile0 + col / kTileTokens) * kTileTokens + col % kTileTokens] : 0.0f;
#pragma unroll
                    for (int n = 0; n < S::nt; ++n)
                        *reinterpret_cast<float2*>(tile + fc * S::epi_stride + n * 8 + 2 * tig) =
                            make_float2(acc[m][0][n][2 * p] * g, acc[m][0][n][2 * p + 1] * g);
                }
                __syncwarp();
#pragma unroll
                for (int idx = lane; idx < 16 * (S::warp_feat / 4); idx += 32) {
                    const int lc = idx / (S::warp_feat / 4), r4 = (idx % (S::warp_feat / 4)) * 4;
                    const int col = base + lc;
                    if (col >= columns) continue;
                    const int64_t row = row0 + first + col;
                    const int f = rb * S::features + warp_n * S::warp_feat + r4;
                    float4 v = *reinterpret_cast<const float4*>(tile + lc * S::epi_stride + r4);
                    if (a.wk) {   // the combine folded in: each token's experts summed where they land (no [pairs][d] rows)
                        const float w = a.wk[a.slot[row]];
                        v.x *= w; v.y *= w; v.z *= w; v.w *= w;
                        atomicAdd(reinterpret_cast<float4*>(a.dm + (int64_t) a.ids[row] * a.ld + f), v);
                    } else {
                        *reinterpret_cast<float4*>(a.dm + (int64_t) a.slot[row] * a.ld + f) = v;
                    }
                }
                __syncwarp();
            }
        }
    }
#else
    __trap();
#endif
}

// ---- the launcher: the maps of a batch's experts (cached by address: a VRAM or staging slot's map stays the same), a
// persistent grid of the GPU's SMs
using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* q = nullptr;
        cudaDriverEntryPointQueryResult r{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &q, 12000, cudaEnableDefault, &r) != cudaSuccess ||
            r != cudaDriverEntryPointSuccess) {
            (void) cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(q);
    }();
    return f;
}

bool fits(int64_t d, int64_t ff) { return d % kStep == 0 && ff % kStep == 0 && ff % 64 == 0 && d % 128 == 0; }

// a map of rows x k NVFP4 values at `base`, boxes of a stage's bytes by `features` rows; cached (the host's)
template <bool GATE> int map_of(const uint8_t* base, int rows, int k, MapBytes* out) {
    using S = Shape<GATE>;
    struct Key {
        uintptr_t a;
        int rows, k, gate;
        bool operator==(const Key& o) const { return a == o.a && rows == o.rows && k == o.k && gate == o.gate; }
    };
    struct H {
        size_t operator()(const Key& x) const { return std::hash<uintptr_t>()(x.a) ^ ((size_t) x.rows << 20) ^ ((size_t) x.k << 40) ^ x.gate; }
    };
    static std::mutex mu;
    static std::unordered_map<Key, MapBytes, H> cache;
    const Key key{(uintptr_t) base, rows, k, GATE ? 1 : 0};
    {
        std::lock_guard<std::mutex> l(mu);
        auto it = cache.find(key);
        if (it != cache.end()) {
            *out = it->second;
            return 0;
        }
    }
    const EncodeFn f = encode_fn();
    if (f == nullptr) return ns_fail("ns_qw4s_fp4_moe: cuTensorMapEncodeTiled is unavailable");
    if (((uintptr_t) base & 15u) != 0) return ns_fail("ns_qw4s_fp4_moe: an expert matrix not 16-byte aligned");
    const uint64_t row_bytes = (uint64_t) k / 64 * 36;
    const cuuint64_t dim[2] = {row_bytes, (cuuint64_t) rows}, str[1] = {row_bytes};
    const cuuint32_t box[2] = {(cuuint32_t) kStepBytes, (cuuint32_t) S::features}, es[2] = {1, 1};
    MapBytes m{};
    if (f(reinterpret_cast<CUtensorMap*>(&m), CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<uint8_t*>(base), dim, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
          CU_TENSOR_MAP_SWIZZLE_NONE, GATE ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        return ns_fail("ns_qw4s_fp4_moe: an expert's tensor map failed");
    std::lock_guard<std::mutex> l(mu);
    if (cache.size() > (1u << 16)) cache.clear();
    cache[key] = m;
    *out = m;
    return 0;
}

// one product over the experts [e0, e0 + n): their maps (rows of the matrix at w_off), the persistent grid
template <bool GATE> int launch(ns_gpu* g, Args a, const uint64_t* blobs_host, int e0, int map_rows, size_t w_off, int64_t rows_max) {
    using S = Shape<GATE>;
    static thread_local Maps maps;
    for (int j = 0; j < a.n; ++j) {
        a.blob[j] = (const uint8_t*) blobs_host[e0 + j];
        if (int r = map_of<GATE>(a.blob[j] + w_off, map_rows, a.k, &maps.w[j])) return r;
    }
    static std::atomic<int> sms[64];
    if (g->dev < 0 || g->dev >= 64) return ns_fail("ns_qw4s_fp4_moe: device ordinal out of range");
    if (sms[g->dev].load(std::memory_order_acquire) == 0) {
        NS_CU(cudaFuncSetAttribute(kernel<GATE>, cudaFuncAttributeMaxDynamicSharedMemorySize, S::smem));
        int c = 0;
        NS_CU(cudaDeviceGetAttribute(&c, cudaDevAttrMultiProcessorCount, g->dev));
        sms[g->dev].store(c, std::memory_order_release);
    }
    const int64_t tasks = ((rows_max + 2 * kTileTokens - 1) / (2 * kTileTokens) + a.n) * (a.rows / S::features);
    const unsigned grid = (unsigned) std::min<int64_t>(tasks, sms[g->dev].load(std::memory_order_acquire));
    kernel<GATE><<<grid, S::threads, S::smem, g->q>>>(maps, a);
    NS_LAUNCH_CHECK();
    return 0;
}

}  // namespace tma

// the gate/up product's blocks of tma::kGateTiles tiles (blk_gate [n + 1], an inclusive scan as plan_kernel's)
__global__ void plan_gate_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ blk_gate) {
    __shared__ int32_t gs[1024];
    const int j = threadIdx.x;
    const int cnt = j < n ? bounds[j + 1] - bounds[j] : 0;
    gs[j] = (cnt + tma::kGateTiles * kTileTokens - 1) / (tma::kGateTiles * kTileTokens);
    __syncthreads();
    for (int o = 1; o < (int) blockDim.x; o <<= 1) {
        const int32_t c = j >= o ? gs[j - o] : 0;
        __syncthreads();
        gs[j] += c;
        __syncthreads();
    }
    if (j < n) blk_gate[j + 1] = gs[j];
    if (j == 0) blk_gate[0] = 0;
}

__device__ __forceinline__ float fin_sigm(float v) { return 1.0f / (1.0f + __expf(-v)); }

// the MoE's end into the streams: v = the experts (K rows a token times their weights, or one combined row: K 0) +
// sigmoid(shg) * the shared expert, x [t][g] += v * inj [t][g] (qw4.cu's moe_finish_k, four columns a thread)
__global__ void fin_k(float* x, const float* e, const float* w, const float* sh, const float* shg, const float* inj, int64_t T, int K, int G, int64_t C) {
    const int64_t i = (blockIdx.x * (int64_t) blockDim.x + threadIdx.x) * 4;
    if (i >= T * C) return;
    const int64_t t = i / C, c = i % C;
    float4 v;
    if (K == 0) {
        v = *(const float4*) (e + t * C + c);
    } else {
        v = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int k = 0; k < K; ++k) {
            const float ww = w[t * K + k];
            const float4 u = *(const float4*) (e + (t * K + k) * C + c);
            v.x += ww * u.x; v.y += ww * u.y; v.z += ww * u.z; v.w += ww * u.w;
        }
    }
    if (sh) {
        const float gg = fin_sigm(shg[t]);
        const float4 u = *(const float4*) (sh + t * C + c);
        v.x += gg * u.x; v.y += gg * u.y; v.z += gg * u.z; v.w += gg * u.w;
    }
    for (int g = 0; g < G; ++g) {
        const float j = inj[t * G + g];
        float4* o = (float4*) (x + (t * G + g) * C + c);
        float4 y = *o;
        y.x += v.x * j; y.y += v.y * j; y.z += v.z * j; y.w += v.w * j;
        *o = y;
    }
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

// ns_qw4s_fp4_moe with the blobs' addresses on the host too: Basalt's TMA products where the widths fit (NS_QW4_FP4_TMA=0:
// this file's own); the rest as ns_qw4s_fp4_moe
extern "C" int ns_qw4s_fp4_moe_host(ns_gpu* g, const uint64_t* blobs, const uint64_t* blobs_host, const int32_t* bounds, const int32_t* tok,
                                    const int32_t* slot, int64_t n, int64_t R, const float* x, int64_t T, int64_t d, int64_t ff, size_t down_off,
                                    size_t tail_off, void* scratch, float* act, float* eo, const float* wk) {
    static const bool on = [] { const char* e = std::getenv("NS_QW4_FP4_TMA"); return !(e && e[0] == '0'); }();
    static std::atomic<bool> said{false};
    const bool take = on && blobs_host != nullptr && tma::fits(d, ff) && tma::encode_fn() != nullptr;
    if (!said.exchange(true))
        std::fprintf(stderr, "[qwen4 silo: a prompt's experts on %s]\n", take ? "Basalt's TMA products" : "the silo's own FP4 products");
    if (!take) return wk ? 1 : ns_qw4s_fp4_moe(g, blobs, bounds, tok, slot, n, R, x, T, d, ff, down_off, tail_off, scratch, act, eo);
    NS_TRY
    if (n < 1 || n > 1024 || R < 1 || T < 1) return ns_fail("ns_qw4s_fp4_moe: 1..1024 experts, rows and tokens");
    NS_CU(cudaSetDevice(g->dev));
    const Parts p = parts(T, R, n, d, ff);
    uint8_t* s = (uint8_t*) scratch;
    uint8_t* a4x = s + p.a4x;
    float* gsx = (float*) (s + p.gsx);
    int32_t* tile_off = (int32_t*) (s + p.tile_off);
    int32_t* blk_off = (int32_t*) (s + p.blk_off);
    int32_t* blk_gate = (int32_t*) (s + p.blk_gate);
    uint8_t* a4h = s + p.a4h;
    float* gsh = (float*) (s + p.gsh);
    const unsigned pt = (unsigned) ((n + 31) / 32 * 32);
    plan_kernel<<<1, pt, 0, g->q>>>(bounds, (int) n, tile_off, blk_off);
    plan_gate_kernel<<<1, pt, 0, g->q>>>(bounds, (int) n, blk_gate);
    NS_LAUNCH_CHECK();
    if (int r = quantize<true>(g, x, nullptr, nullptr, 0, a4x, gsx, d, d, T)) return r;
    // gate/up a batch of experts a launch (their maps in the arguments), then the SwiGLU rows to tiles, then down
    for (int e0 = 0; e0 < (int) n; e0 += tma::kMaxBatch) {
        tma::Args a{};
        a.n = (int) std::min<int64_t>(tma::kMaxBatch, n - e0);
        a.rows = (int) ff; a.half = (int) ff; a.k = (int) d;
        a.a4 = a4x; a.a4s = a4x + (size_t) T * (size_t) (d / 2); a.gs = gsx;
        a.bounds = bounds + e0; a.tile_off = tile_off + e0; a.blk_off = blk_off + e0; a.blk_gate = blk_gate + e0; a.ids = tok;
        a.h = act; a.ld = ff; a.tail_off = tail_off;
        if (int r = tma::launch<true>(g, a, blobs_host, e0, (int) (2 * ff), 0, R)) return r;
    }
    if (int r = quantize<false>(g, act, bounds, tile_off, (int) n, a4h, gsh, ff, ff, R)) return r;
    for (int e0 = 0; e0 < (int) n; e0 += tma::kMaxBatch) {
        tma::Args a{};
        a.n = (int) std::min<int64_t>(tma::kMaxBatch, n - e0);
        a.rows = (int) d; a.half = 0; a.k = (int) ff;
        a.a4 = a4h; a.gs = gsh;
        a.bounds = bounds + e0; a.tile_off = tile_off + e0; a.blk_off = blk_off + e0; a.blk_gate = blk_gate + e0; a.ids = tok;
        a.dm = eo; a.slot = slot; a.ld = d; a.wk = wk;
        if (int r = tma::launch<false>(g, a, blobs_host, e0, (int) d, down_off, R)) return r;
    }
    return 0;
    NS_CATCH
}

// the whole of a prompt's MoE after the routing: the experts' products and their end into the streams xs (G of them,
// inj [T][G]; sh / shg the shared expert and its gate, or sh null). On the TMA products the combine is folded into the
// down's epilogue (eo [T][d] then, summed by atomics; NS_QW4_MOE_COMB=0: eo [R][d] and a K-way finish)
extern "C" int ns_qw4s_fp4_moe_fin(ns_gpu* g, const uint64_t* blobs, const uint64_t* blobs_host, const int32_t* bounds, const int32_t* tok,
                                   const int32_t* slot, int64_t n, int64_t R, const float* x, int64_t T, int64_t d, int64_t ff, size_t down_off,
                                   size_t tail_off, void* scratch, float* act, float* eo, const float* wts, int64_t K, float* xs, const float* sh,
                                   const float* shg, const float* inj, int64_t G) {
    static const bool comb = [] { const char* e = std::getenv("NS_QW4_MOE_COMB"); return !(e && e[0] == '0'); }();
    NS_TRY
    if (d % 4) return ns_fail("ns_qw4s_fp4_moe_fin: d a multiple of 4");
    NS_CU(cudaSetDevice(g->dev));
    int kk = (int) K;
    int r = 1;
    if (comb) {
        NS_CU(cudaMemsetAsync(eo, 0, (size_t) T * (size_t) d * sizeof(float), g->q));
        r = ns_qw4s_fp4_moe_host(g, blobs, blobs_host, bounds, tok, slot, n, R, x, T, d, ff, down_off, tail_off, scratch, act, eo, wts);
        if (r < 0) return r;
        if (r == 0) kk = 0;
    }
    if (r == 1 && (r = ns_qw4s_fp4_moe_host(g, blobs, blobs_host, bounds, tok, slot, n, R, x, T, d, ff, down_off, tail_off, scratch, act, eo, nullptr)) != 0) return r;
    const int64_t quads = T * d / 4;
    fin_k<<<(unsigned) ((quads + 255) / 256), 256, 0, g->q>>>(xs, eo, wts, sh, shg, inj, T, kk, (int) G, d);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}
