// moe.cu: the nemochonk silo's routed experts of a prompt pass (silo.h: ns_ncs_moe) - the qwen4 silo's lovelace
// variant's grouped expert products (kernels/llm/qwen4/silo/variants/lovelace/moe.cu), copied and changed for this
// model's experts: no gate (up, the ReLU-tanh-squared middle in the product's epilogue, written as half; then down), the
// up and down blocks at addresses of their own (cache slots on the card), the latent rows read through each entry's token.
// A batch of experts is expanded to half (nh_blocks.cuh's pieces, the values ns_nh_dequant_f16 gives), then the two
// grouped products on the tensor cores over tiles of up to 128 rows of one expert (mma.sync m16n8k16, float32 sums).
// Half activations: not the bits of the int8 products (nc.cu xmv) - for passes of many rows only. (Rounding the rows as
// the reference's int8 blocks do before the half products was tried: KL 0.00660 / 0.00500 against 0.00631 / 0.00496.)
#include "ns.h"
#include "ns_internal.hpp"
#include "nh_blocks.cuh"
#include "silo.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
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

// relu(16 tanh(u / 16))^2 (a prompt pass's middle: the library's tanh; decode's exact form is nc.cu's)
__device__ __forceinline__ float act(float u) {
    const float r = fmaxf(16.0f * tanhf(u * 0.0625f), 0.0f);
    return r * r;
}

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

// A tile's product, W [n][k] the expert's matrix, the block 128 columns. X's rows (k halves each, k apart): row
// xmap[row0 + r], or row0 + r without a map.
//   GU (the up product): Y half [.][ldy] = act(X W^T) at row row0 + r;
//   else (the down product): Y float32 [.][ldy] at row row0 + r.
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
    const int n0 = blockIdx.x * BN;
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
        const int mrow = n0 + row;
        bok[i] = mrow < n;
        brow[i] = W + (int64_t) (bok[i] ? mrow : 0) * k;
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
        __half* O = reinterpret_cast<__half*>(Y);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = wm + i * 16 + (lane >> 2), c = n0 + wn + j * 8 + (lane & 3) * 2;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int rr = r + h * 8;
                    if (rr >= m || c >= n) continue;
                    __half* o = O + (int64_t) (row0 + rr) * ldy + c;
                    o[0] = __float2half_rn(act(acc[i][j][2 * h]));
                    if (c + 1 < n) o[1] = __float2half_rn(act(acc[i][j][2 * h + 1]));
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
                    float* o = O + (int64_t) (ymap ? ymap[row0 + rr] : row0 + rr) * ldy + c;
                    o[0] = acc[i][j][2 * h];
                    if (c + 1 < n) o[1] = acc[i][j][2 * h + 1];
                }
            }
        }
    }
}

size_t up256(size_t n) { return (n + 255) / 256 * 256; }

bool type_ok(int type, int64_t values) {
    switch (type) {
#define NCS_OK(T) case T: return values % nsq::Fmt<T>::qk == 0;
        NSQ_TYPES(NCS_OK)
#undef NCS_OK
    }
    return false;
}

template<int T> void launch_deq(cudaStream_t q, const uint64_t* addrs, int64_t nsub, __half* W, int64_t per, int64_t dst_off, int64_t batch) {
    deq_k<T><<<dim3((unsigned) ((nsub + 127) / 128), (unsigned) batch), 128, 0, q>>>(addrs, 0, nsub, W, per, dst_off);
}

bool deq(cudaStream_t q, int type, const uint64_t* addrs, int64_t nsub, __half* W, int64_t per, int64_t dst_off, int64_t batch) {
    switch (type) {
#define NCS_DEQ(T) case T: launch_deq<T>(q, addrs, nsub, W, per, dst_off, batch); return true;
        NSQ_TYPES(NCS_DEQ)
#undef NCS_DEQ
    }
    return false;
}

// the scratch's parts: x as half, the middle rows as half, the tiles, the batch's addresses, then the batch's matrices
struct Layout {
    size_t xh, ah, tiles, addrs, w, per;
};

Layout layout(int64_t T, int64_t R, int64_t n, int64_t d, int64_t ff) {
    Layout l{};
    size_t at = 0;
    l.xh = at;    at += up256((size_t) T * d * 2);
    l.ah = at;    at += up256((size_t) R * ff * 2);
    l.tiles = at; at += up256((size_t) (R / BM + n + 1) * sizeof(Tile));
    l.addrs = at; at += up256((size_t) n * 16);
    l.w = at;
    l.per = (size_t) 2 * d * ff * 2;
    return l;
}

}  // namespace

extern "C" {

size_t ns_ncs_moe_scratch(int64_t T, int64_t R, int64_t n, int64_t d, int64_t ff, int64_t batch) {
    const Layout l = layout(T, R, n, d, ff);
    return l.w + (size_t) (batch > 0 ? batch : 1) * l.per + 256;
}

int ns_ncs_moe(ns_gpu* g, int type_up, int type_down, const uint64_t* up_addrs, const uint64_t* down_addrs, const int32_t* bounds, int64_t n,
               const int32_t* tok, const float* x, int64_t T, int64_t d, int64_t ff, void* scratch, size_t scratch_bytes, float* y) {
    NS_TRY
    if (n <= 0) return 0;
    const int64_t R = bounds[n];
    if (R <= 0) return 0;
    if (d % 32 != 0 || ff % 64 != 0 || T <= 0 || ((uintptr_t) scratch & 15) != 0) return 1;
    if (!type_ok(type_up, ff * d) || !type_ok(type_down, ff * d)) return 1;
    const Layout l = layout(T, R, n, d, ff);
    if (scratch_bytes < l.w + l.per) return 1;
    const int64_t batch_max = (int64_t) ((scratch_bytes - l.w) / l.per);
    NS_CU(cudaSetDevice(g->dev));
    cudaStream_t q = g->q;
    uint8_t* s = reinterpret_cast<uint8_t*>(scratch);
    __half* xh = reinterpret_cast<__half*>(s + l.xh);
    __half* ah = reinterpret_cast<__half*>(s + l.ah);
    Tile* dtiles = reinterpret_cast<Tile*>(s + l.tiles);
    uint64_t* daddrs = reinterpret_cast<uint64_t*>(s + l.addrs);
    __half* W = reinterpret_cast<__half*>(s + l.w);
    const int64_t per = (int64_t) (l.per / 2);
    to_half_k<<<(unsigned) ((T * d + 255) / 256), 256, 0, q>>>(x, xh, T * d);
    // every batch's tiles and addresses in one upload (the tiles of batch b from first[b])
    std::vector<Tile> tiles;
    std::vector<int64_t> first;
    std::vector<uint64_t> addrs((size_t) 2 * n);
    for (int64_t b0 = 0; b0 < n; b0 += batch_max) {
        const int64_t b1 = b0 + batch_max < n ? b0 + batch_max : n;
        first.push_back((int64_t) tiles.size());
        for (int64_t j = b0; j < b1; ++j)
            for (int32_t r = bounds[j]; r < bounds[j + 1]; r += BM)
                tiles.push_back(Tile{(int32_t) (j - b0), r, (bounds[j + 1] - r) < BM ? bounds[j + 1] - r : BM, 0});
        for (int64_t j = b0; j < b1; ++j) {
            addrs[(size_t) j] = up_addrs[j];
            addrs[(size_t) (n + j)] = down_addrs[j];
        }
    }
    first.push_back((int64_t) tiles.size());
    if (tiles.empty()) return 0;
    if (tiles.size() > (size_t) (R / BM + n + 1)) return ns_fail("ns_ncs_moe: more tiles than the scratch holds");
    NS_CU(cudaMemcpyAsync(dtiles, tiles.data(), tiles.size() * sizeof(Tile), cudaMemcpyHostToDevice, q));
    NS_CU(cudaMemcpyAsync(daddrs, addrs.data(), addrs.size() * 8, cudaMemcpyHostToDevice, q));
    const size_t smem = (size_t) STAGES * 2 * TILE * sizeof(__half);
    static bool attr = false;
    if (!attr) {
        NS_CU(cudaFuncSetAttribute(moe_gemm_k<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
        NS_CU(cudaFuncSetAttribute(moe_gemm_k<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
        attr = true;
    }
    int bi = 0;
    for (int64_t b0 = 0; b0 < n; b0 += batch_max, ++bi) {
        const int64_t b1 = b0 + batch_max < n ? b0 + batch_max : n, nb = b1 - b0;
        const int64_t t0 = first[bi], nt = first[bi + 1] - t0;
        if (nt == 0) continue;
        if (!deq(q, type_up, daddrs + b0, ff * d / 32, W, per, 0, nb) || !deq(q, type_down, daddrs + n + b0, ff * d / 32, W, per, ff * d, nb))
            return ns_fail("ns_ncs_moe: a type without an expansion");
        moe_gemm_k<true><<<dim3((unsigned) ((ff + BN - 1) / BN), (unsigned) nt), THREADS, smem, q>>>(dtiles + t0, xh, tok, W, per, 0, ah, nullptr, (int) ff,
                                                                                                    (int) d, ff);
        moe_gemm_k<false><<<dim3((unsigned) ((d + BN - 1) / BN), (unsigned) nt), THREADS, smem, q>>>(dtiles + t0, ah, nullptr, W, per, ff * d, y, nullptr,
                                                                                                     (int) d, (int) ff, d);
    }
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

}  // extern "C"
