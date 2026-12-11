// moe.cu (the lovelace variant): a prompt pass's routed GGUF experts, a layer in a few launches.
//
// The engine's own path (llm/qwen4: moe_grouped) takes the routed experts one at a time: its rows gathered to half, its
// gate and up matrices expanded to half, a GEMM, the SwiGLU, its down matrix expanded, a GEMM, the rows scattered - eight
// launches an expert, 2,000 a layer of a 4,096-row pass, each a few hundred microseconds of a card that is mostly idle
// in them (measured on the RTX 3500 Ada Laptop: 49 ms a layer, half of a prompt's time). Here the experts go a batch
// at a time: the batch's matrices expanded in three launches (gate, up, down; nh_blocks.cuh's pieces, the values
// ns_nh_dequant_f16 gives), then two grouped products on the tensor cores over tiles of up to 128 rows of one expert -
//   gate + up: the rows read from x's halves through the rows' tokens, a block 128 rows x 64 columns of gate and the
//              same 64 of up, their SwiGLU taken in the block and written as half;
//   down:      those rows against the down matrix, each written to its output row (eo, by the rows' slots).
// The products are ns_hgemm.cu's (mma.sync m16n8k16, float32 sums, a three-stage cp.async pipeline, the swizzled tiles),
// with the tiles' rows through a map and the m16 tiles past a tile's rows skipped.
//
// The engine takes this op when the variant has it and falls back to its own path when it returns 1.
#include "ns.h"
#include "ns_internal.hpp"
#include "nh_blocks.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr int BM = 128, BN = 128, BK = 32, STAGES = 3, THREADS = 256;
constexpr int TILE = BM * BK;   // halves of one operand's stage (BM == BN)

// up to BM rows of one expert: its place in the batch, its first row (of the layer's rows, grouped by expert), its rows
struct Tile {
    int32_t w, row0, n, pad;
};

__device__ __forceinline__ int swz(int row, int chunk) { return row * BK + ((chunk ^ ((row >> 1) & 3)) << 3); }

__device__ __forceinline__ void cp16(void* smem, const void* gmem, bool ok) {
    const uint32_t s = (uint32_t) __cvta_generic_to_shared(smem);
    const int n = ok ? 16 : 0;   // a row past the tile's / the matrix's: 16 bytes of zeros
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

__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

__global__ void to_half_k(const float* __restrict__ x, __half* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half_rn(x[i]);
}

// a batch's matrices to half: expert blockIdx.y's matrix at `off` of its blob to W + blockIdx.y * per + dst_off, a thread
// a piece of 32 (nh_iq.cu's expand_h_k over a table of blobs)
template<int T>
__global__ void deq_k(const uint64_t* __restrict__ addrs, int64_t off, int64_t nsub, __half* __restrict__ W, int64_t per, int64_t dst_off) {
    const int64_t j = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= nsub) return;
    const uint8_t* src = reinterpret_cast<const uint8_t*>(addrs[blockIdx.y]) + off;
    __half* dst = W + (int64_t) blockIdx.y * per + dst_off;
    constexpr int spb = nsq::Fmt<T>::qk / 32;
    nsq::Sub p;
    nsq::sub<T>(src + (j / spb) * nsq::Fmt<T>::bytes, (int) (j % spb), p);
    uint4 o[4];
    uint32_t* w = reinterpret_cast<uint32_t*>(o);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float sc = i < 4 ? p.s0 : p.s1, of = i < 4 ? p.m0 : p.m1;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const __half2 h = __floats2half2_rn(sc * (float) (int8_t) (p.v[i] >> (16 * k)) + of, sc * (float) (int8_t) (p.v[i] >> (16 * k + 8)) + of);
            w[2 * i + k] = *reinterpret_cast<const uint32_t*>(&h);
        }
    }
    uint4* out = reinterpret_cast<uint4*>(dst + j * 32);
#pragma unroll
    for (int q = 0; q < 4; ++q) out[q] = o[q];
}

// A tile's product. X's rows (k halves each, k apart): row xmap[row0 + r], or row0 + r without a map.
//   GU: W = the expert's gate [n][k] then up [n][k]; the block is 64 columns of each (the B tile's rows a warp column at a
//       time: 16 of gate, the same 16 of up), Y half [.][ldy] = silu(gate) x up, at row row0 + r.
//   else: W [n][k]; the block 128 columns; Y float32 [.][ldy] at row ymap[row0 + r].
template<bool GU>
__global__ void __launch_bounds__(THREADS) moe_gemm_k(const Tile* __restrict__ tiles, const __half* __restrict__ X, const int32_t* __restrict__ xmap,
                                                      const __half* __restrict__ W, int64_t per, int64_t woff, void* __restrict__ Y,
                                                      const int32_t* __restrict__ ymap, int n, int k, int64_t ldy) {
    const Tile t = tiles[blockIdx.y];
    const int m = t.n, row0 = t.row0;
    W += (int64_t) t.w * per + woff;
    extern __shared__ __align__(128) __half sm[];
    __half* sa = sm;                       // [STAGES][BM][BK]
    __half* sb = sm + STAGES * TILE;       // [STAGES][BN][BK]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n0 = blockIdx.x * (GU ? 64 : BN);
    const int wm = (warp >> 2) * 64, wn = (warp & 3) * 32;   // the warp's 64 x 32 of the tile
    const int nk = (k + BK - 1) / BK;
    // the warp's m16 tiles that hold rows of the tile
    const int ni = m <= wm ? 0 : ((m - wm + 15) >> 4 < 4 ? (m - wm + 15) >> 4 : 4);

    // this thread's two rows of each operand (a stage: each operand 128 rows x 4 chunks of 16 bytes, two chunks a thread)
    const __half* arow[2];
    const __half* brow[2];
    bool aok[2], bok[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int row = (tid + i * THREADS) >> 2;
        aok[i] = row < m;
        const int r = row0 + (aok[i] ? row : 0);
        arow[i] = X + (int64_t) (xmap ? xmap[r] : r) * k;
        if (GU) {
            const int q = row & 31, mrow = n0 + (row >> 5) * 16 + (q & 15);
            bok[i] = mrow < n;
            brow[i] = W + (q < 16 ? 0 : (int64_t) n * k) + (int64_t) (bok[i] ? mrow : 0) * k;
        } else {
            const int mrow = n0 + row;
            bok[i] = mrow < n;
            brow[i] = W + (int64_t) (bok[i] ? mrow : 0) * k;
        }
    }
    auto load = [&](int st, int kt) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c = tid + i * THREADS, row = c >> 2, ch = c & 3;
            const int gk = kt * BK + ch * 8;
            const bool kin = gk < k;
            cp16(sa + st * TILE + swz(row, ch), arow[i] + (kin ? gk : 0), aok[i] && kin);
            cp16(sb + st * TILE + swz(row, ch), brow[i] + (kin ? gk : 0), bok[i] && kin);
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
        if (ni == 0) continue;
        const __half* A = sa + (kt % STAGES) * TILE;
        const __half* B = sb + (kt % STAGES) * TILE;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {   // two k16 steps of the 32
            uint32_t af[4][4], bf[2][4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {   // A: row lane % 16 of the m16 tile, chunk ks * 2 + lane / 16
                if (i >= ni) continue;
                const int row = wm + i * 16 + (lane & 15);
                ldm4(af[i], A + swz(row, ks * 2 + (lane >> 4)));
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {   // B: two n8 tiles a load - lanes 0-15 the first, 16-31 the second
                const int row = wn + j * 16 + (lane & 7) + ((lane >> 4) << 3);
                ldm4(bf[j], B + swz(row, ks * 2 + ((lane >> 3) & 1)));
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (i >= ni) continue;
#pragma unroll
                for (int j = 0; j < 4; ++j) mma(acc[i][j], af[i], bf[j >> 1][(j & 1) * 2], bf[j >> 1][(j & 1) * 2 + 1]);
            }
        }
    }
    asm volatile("cp.async.wait_group 0;\n");
    // c0, c1: row lane / 4, columns (lane % 4) * 2 and + 1; c2, c3: eight rows down
    if (GU) {
        // acc[i][0..1]: the warp's 16 columns of gate; acc[i][2..3]: the same 16 of up
        __half* O = reinterpret_cast<__half*>(Y);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int r = wm + i * 16 + (lane >> 2), c = n0 + (warp & 3) * 16 + j * 8 + (lane & 3) * 2;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int rr = r + h * 8;
                    if (rr >= m || c >= n) continue;
                    __half* o = O + (int64_t) (row0 + rr) * ldy + c;
                    o[0] = __float2half_rn(silu(acc[i][j][2 * h]) * acc[i][j + 2][2 * h]);
                    if (c + 1 < n) o[1] = __float2half_rn(silu(acc[i][j][2 * h + 1]) * acc[i][j + 2][2 * h + 1]);
                }
            }
        }
    } else {
        float* O = reinterpret_cast<float*>(Y);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = wm + i * 16 + (lane >> 2), c = n0 + wn + j * 8 + (lane & 3) * 2;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int rr = r + h * 8;
                    if (rr >= m || c >= n) continue;
                    float* o = O + (int64_t) ymap[row0 + rr] * ldy + c;
                    o[0] = acc[i][j][2 * h];
                    if (c + 1 < n) o[1] = acc[i][j][2 * h + 1];
                }
            }
        }
    }
}

size_t up256(size_t n) { return (n + 255) / 256 * 256; }

// the scratch's parts before the batch's matrices
struct Layout {
    size_t xh, ah, tiles, addrs, w, per;   // offsets (bytes); per: an expert's three matrices (bytes)
};

Layout layout(int64_t T, int64_t R, int64_t n, int64_t d, int64_t ff) {
    Layout l{};
    size_t at = 0;
    l.xh = at;    at += up256((size_t) T * d * 2);
    l.ah = at;    at += up256((size_t) R * ff * 2);
    l.tiles = at; at += up256((size_t) (R / BM + n + 1) * sizeof(Tile));
    l.addrs = at; at += up256((size_t) n * 8);
    l.w = at;
    l.per = (size_t) 3 * d * ff * 2;
    return l;
}

template<int T> int launch_deq(cudaStream_t q, const uint64_t* addrs, int64_t off, int64_t nsub, __half* W, int64_t per, int64_t dst_off, int64_t batch) {
    deq_k<T><<<dim3((unsigned) ((nsub + 127) / 128), (unsigned) batch), 128, 0, q>>>(addrs, off, nsub, W, per, dst_off);
    return 0;
}

bool deq(cudaStream_t q, int type, const uint64_t* addrs, int64_t off, int64_t nsub, __half* W, int64_t per, int64_t dst_off, int64_t batch) {
    switch (type) {
#define QW4S_DEQ(T) case T: launch_deq<T>(q, addrs, off, nsub, W, per, dst_off, batch); return true;
        NSQ_TYPES(QW4S_DEQ)
#undef QW4S_DEQ
    }
    return false;
}

bool type_ok(int type, int64_t values) {
    switch (type) {
#define QW4S_OK(T) case T: return values % nsq::Fmt<T>::qk == 0;
        NSQ_TYPES(QW4S_OK)
#undef QW4S_OK
    }
    return false;
}

}  // namespace

extern "C" {

// the scratch ns_qw4s_gguf_moe needs to take `batch` experts at a time
size_t ns_qw4s_gguf_moe_scratch(int64_t T, int64_t R, int64_t n, int64_t d, int64_t ff, int64_t batch) {
    const Layout l = layout(T, R, n, d, ff);
    return l.w + (size_t) (batch > 0 ? batch : 1) * l.per + 256;
}

// A prompt pass's routed GGUF experts (the ones with many rows): see the top of the file.
//   addrs [n], bounds [n + 1]   host arrays: each expert's blob (a device address) and its rows [bounds[j], bounds[j+1])
//   tok [R], slot [R]           device arrays: each row's token (a row of x) and its output row in eo
//   x [T][d]; eo [*][d]; the gate matrix [ff][d] at 0 of a blob, up [ff][d] at up_off, down [d][ff] at down_off
// 0: done (on the GPU's stream); 1: not taken (a type or a shape it does not cover, too little scratch); -1: an error.
int ns_qw4s_gguf_moe(ns_gpu* g, int type_gate, int type_up, int type_down, const uint64_t* addrs, const int32_t* bounds, int64_t n,
                     const int32_t* tok, const int32_t* slot, const float* x, int64_t T, int64_t d, int64_t ff, int64_t up_off, int64_t down_off,
                     void* scratch, size_t scratch_bytes, float* eo) {
    NS_TRY
    if (n <= 0) return 0;
    const int64_t R = bounds[n];
    if (R <= 0) return 0;
    if (d % 32 != 0 || ff % 64 != 0 || T <= 0 || ((uintptr_t) scratch & 15) != 0) return 1;
    if (!type_ok(type_gate, ff * d) || !type_ok(type_up, ff * d) || !type_ok(type_down, ff * d)) return 1;
    const Layout l = layout(T, R, n, d, ff);
    if (scratch_bytes < l.w + l.per) return 1;
    const int64_t batch_max = (int64_t) ((scratch_bytes - l.w) / l.per);
    NS_CU(cudaSetDevice(g->dev));
    uint8_t* sc = (uint8_t*) scratch;
    __half* xh = (__half*) (sc + l.xh);
    __half* ah = (__half*) (sc + l.ah);
    Tile* tiles_d = (Tile*) (sc + l.tiles);
    uint64_t* addrs_d = (uint64_t*) (sc + l.addrs);
    __half* W = (__half*) (sc + l.w);
    const int64_t per = 3 * d * ff;   // halves

    // the tiles, a batch after the other (a tile's w: its expert's place in its batch)
    static thread_local std::vector<Tile> tiles;
    static thread_local std::vector<int64_t> first;   // each batch's first tile
    tiles.clear();
    first.clear();
    for (int64_t b0 = 0; b0 < n; b0 += batch_max) {
        first.push_back((int64_t) tiles.size());
        const int64_t b1 = b0 + batch_max < n ? b0 + batch_max : n;
        for (int64_t e = b0; e < b1; ++e)
            for (int32_t r = bounds[e]; r < bounds[e + 1]; r += BM)
                tiles.push_back(Tile{(int32_t) (e - b0), r, bounds[e + 1] - r < BM ? bounds[e + 1] - r : BM, 0});
    }
    first.push_back((int64_t) tiles.size());
    if (tiles.empty()) return 0;
    if (tiles.size() > (size_t) (R / BM + n + 1)) return ns_fail("ns_qw4s_gguf_moe: more tiles than the scratch holds");
    cudaStream_t q = g->q;
    // NS_QW4S_MOE_TIME=1 (a check: syncs): the parts' times, summed and printed every 40 calls
    static const bool timed = [] { const char* e = getenv("NS_QW4S_MOE_TIME"); return e && e[0] == '1'; }();
    static double tsum[4];
    static int64_t tcalls = 0, ttiles = 0, texp = 0;
    auto tnow = std::chrono::steady_clock::now();
    auto lap = [&](int part) {
        if (!timed) return;
        cudaStreamSynchronize(q);
        const auto t1 = std::chrono::steady_clock::now();
        tsum[part] += std::chrono::duration<double, std::milli>(t1 - tnow).count();
        tnow = t1;
    };
    lap(3);
    NS_CU(cudaMemcpyAsync(tiles_d, tiles.data(), tiles.size() * sizeof(Tile), cudaMemcpyHostToDevice, q));
    NS_CU(cudaMemcpyAsync(addrs_d, addrs, (size_t) n * 8, cudaMemcpyHostToDevice, q));
    to_half_k<<<(unsigned) ((T * d + 255) / 256), 256, 0, q>>>(x, xh, T * d);
    NS_LAUNCH_CHECK();
    constexpr int smem = 2 * STAGES * TILE * (int) sizeof(__half);   // 48 KiB
    const int64_t nsub = ff * d / 32;
    int64_t bi = 0;
    for (int64_t b0 = 0; b0 < n; b0 += batch_max, ++bi) {
        const int64_t nb = b0 + batch_max < n ? n - b0 < batch_max ? n - b0 : batch_max : n - b0;
        const int64_t nt = first[bi + 1] - first[bi];
        if (nt == 0) continue;
        deq(q, type_gate, addrs_d + b0, 0, nsub, W, per, 0, nb);
        deq(q, type_up, addrs_d + b0, up_off, nsub, W, per, ff * d, nb);
        deq(q, type_down, addrs_d + b0, down_off, nsub, W, per, 2 * ff * d, nb);
        NS_LAUNCH_CHECK();
        lap(0);
        moe_gemm_k<true><<<dim3((unsigned) (ff / 64), (unsigned) nt), THREADS, smem, q>>>(tiles_d + first[bi], xh, tok, W, per, 0, ah, nullptr, (int) ff, (int) d, ff);
        lap(1);
        moe_gemm_k<false><<<dim3((unsigned) ((d + BN - 1) / BN), (unsigned) nt), THREADS, smem, q>>>(tiles_d + first[bi], ah, nullptr, W, per, 2 * ff * d, eo, slot, (int) d,
                                                                                                    (int) ff, d);
        NS_LAUNCH_CHECK();
        lap(2);
    }
    if (timed) {
        ttiles += (int64_t) tiles.size();
        texp += n;
        if (++tcalls % 40 == 0)
            fprintf(stderr, "[qw4s moe: %lld calls, %lld experts, %lld tiles: expand %.0f ms, gate+up %.0f ms, down %.0f ms, before %.0f ms]\n", (long long) tcalls,
                    (long long) texp, (long long) ttiles, tsum[0], tsum[1], tsum[2], tsum[3]);
    }
    return 0;
    NS_CATCH
}

}  // extern "C"
