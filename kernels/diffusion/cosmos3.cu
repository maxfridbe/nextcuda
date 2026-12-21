// cosmos3.cu: Cosmos3's own kernels (cosmos3.h) - the bfloat16 fused attention of its two-pathway transformer, its
// squared ReLU and timestep add, and the elementwise / reshuffling operations of Wan 2.2's video VAE (channel RMS norm
// + SiLU, borders, nearest upsampling, the temporal split, AvgDown3D / DupUp3D). The convolutions and matrix products
// are the shared kernels' (nsd.h). On the GPU's stream.
#include "ns.h"
#include "ns_internal.hpp"
#include "cosmos3.h"

#include <cuda_bf16.h>

namespace {

typedef __nv_bfloat16 bf;

constexpr int WG = 256;

__device__ __forceinline__ float b2f(bf h) { return __bfloat162float(h); }
__device__ __forceinline__ bf f2b(float f) { return __float2bfloat16_rn(f); }
__device__ __forceinline__ float rb(float f) { return __bfloat162float(__float2bfloat16_rn(f)); }

inline unsigned nb(int64_t n) { return (unsigned) ((n + WG - 1) / WG); }

// ---- attention: nsd_flash.inc's kernel with bfloat16 operands --------------------------------------------------------

constexpr int FA_D = 128;     // head size
constexpr int FA_BQ = 64;     // query rows a block (16 a warp, 4 warps)
constexpr int FA_BK = 64;     // keys a tile
constexpr int FA_LDK = 136;   // smem row stride in elements: 272 bytes, so a quad's 8 rows land on distinct banks

__device__ __forceinline__ void mma_bf16(float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_bf(float a, float b) {
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}

__global__ void __launch_bounds__(128) flash_k(const bf* __restrict__ q, const bf* __restrict__ k, const bf* __restrict__ v, bf* __restrict__ out,
                                               int Sq, int Skv, int Hq, int Hkv, long qs, long kvs, int causal, long row0, float scale_log2) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    bf* Ks = reinterpret_cast<bf*>(smem_raw);
    bf* Vs = Ks + FA_BK * FA_LDK;
    const int h = blockIdx.y, kvh = h / (Hq / Hkv);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int qrow0 = blockIdx.x * FA_BQ + warp * 16;
    const int r0 = qrow0 + g, r1 = r0 + 8;

    uint32_t qa[8][4];
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        const int d = kk * 16 + 2 * t;
        qa[kk][0] = r0 < Sq ? *reinterpret_cast<const uint32_t*>(q + r0 * qs + (long) h * FA_D + d) : 0u;
        qa[kk][1] = r1 < Sq ? *reinterpret_cast<const uint32_t*>(q + r1 * qs + (long) h * FA_D + d) : 0u;
        qa[kk][2] = r0 < Sq ? *reinterpret_cast<const uint32_t*>(q + r0 * qs + (long) h * FA_D + d + 8) : 0u;
        qa[kk][3] = r1 < Sq ? *reinterpret_cast<const uint32_t*>(q + r1 * qs + (long) h * FA_D + d + 8) : 0u;
    }

    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f; }
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    int kv_end = Skv;
    if (causal) {
        const long last = row0 + (long) blockIdx.x * FA_BQ + FA_BQ;
        kv_end = (int) min((long) Skv, last);
    }
    for (int kt0 = 0; kt0 < kv_end; kt0 += FA_BK) {
        __syncthreads();
        for (int i = threadIdx.x; i < FA_BK * FA_D / 8; i += 128) {
            const int row = i / (FA_D / 8), c = (i % (FA_D / 8)) * 8;
            const int key = kt0 + row;
            uint4 kk4 = make_uint4(0, 0, 0, 0), vv4 = make_uint4(0, 0, 0, 0);
            if (key < Skv) {
                kk4 = *reinterpret_cast<const uint4*>(k + key * kvs + (long) kvh * FA_D + c);
                vv4 = *reinterpret_cast<const uint4*>(v + key * kvs + (long) kvh * FA_D + c);
            }
            *reinterpret_cast<uint4*>(&Ks[row * FA_LDK + c]) = kk4;
            *reinterpret_cast<uint4*>(&Vs[row * FA_LDK + c]) = vv4;
        }
        __syncthreads();

        float s[8][4];
#pragma unroll
        for (int nb_ = 0; nb_ < 8; ++nb_) { s[nb_][0] = s[nb_][1] = s[nb_][2] = s[nb_][3] = 0.0f; }
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
#pragma unroll
            for (int nb_ = 0; nb_ < 8; ++nb_) {
                const bf* kr = &Ks[(nb_ * 8 + g) * FA_LDK + kk * 16 + 2 * t];
                mma_bf16(s[nb_], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], *reinterpret_cast<const uint32_t*>(kr),
                         *reinterpret_cast<const uint32_t*>(kr + 8));
            }
        }
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int nb_ = 0; nb_ < 8; ++nb_) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int col = kt0 + nb_ * 8 + 2 * t + (e & 1);
                const long row = (e >> 1) ? r1 : r0;
                float x = s[nb_][e] * scale_log2;
                if (col >= Skv || (causal && col > row0 + row)) x = -INFINITY;
                s[nb_][e] = x;
                if (e < 2) mx0 = fmaxf(mx0, x); else mx1 = fmaxf(mx1, x);
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
        const float u0 = n0 == -INFINITY ? 0.0f : n0, u1 = n1 == -INFINITY ? 0.0f : n1;
        const float a0 = exp2f(m0 - u0), a1 = exp2f(m1 - u1);
        m0 = n0;
        m1 = n1;
        l0 *= a0;
        l1 *= a1;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            o[i][0] *= a0; o[i][1] *= a0;
            o[i][2] *= a1; o[i][3] *= a1;
        }
#pragma unroll
        for (int nb_ = 0; nb_ < 8; ++nb_) {
            s[nb_][0] = exp2f(s[nb_][0] - u0);
            s[nb_][1] = exp2f(s[nb_][1] - u0);
            s[nb_][2] = exp2f(s[nb_][2] - u1);
            s[nb_][3] = exp2f(s[nb_][3] - u1);
            l0 += s[nb_][0] + s[nb_][1];
            l1 += s[nb_][2] + s[nb_][3];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t pa0 = pack_bf(s[2 * j][0], s[2 * j][1]), pa1 = pack_bf(s[2 * j][2], s[2 * j][3]);
            const uint32_t pa2 = pack_bf(s[2 * j + 1][0], s[2 * j + 1][1]), pa3 = pack_bf(s[2 * j + 1][2], s[2 * j + 1][3]);
#pragma unroll
            for (int nd = 0; nd < 16; ++nd) {
                const int d = nd * 8 + g;
                const bf* v0 = &Vs[(16 * j + 2 * t) * FA_LDK + d];
                __nv_bfloat162 hb0 = __halves2bfloat162(v0[0], v0[FA_LDK]);
                __nv_bfloat162 hb1 = __halves2bfloat162(v0[8 * FA_LDK], v0[9 * FA_LDK]);
                mma_bf16(o[nd], pa0, pa1, pa2, pa3, *reinterpret_cast<uint32_t*>(&hb0), *reinterpret_cast<uint32_t*>(&hb1));
            }
        }
    }
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
#pragma unroll
    for (int nd = 0; nd < 16; ++nd) {
        const int d = nd * 8 + 2 * t;
        if (r0 < Sq) *reinterpret_cast<uint32_t*>(out + ((long) r0 * Hq + h) * FA_D + d) = pack_bf(o[nd][0] * i0, o[nd][1] * i0);
        if (r1 < Sq) *reinterpret_cast<uint32_t*>(out + ((long) r1 * Hq + h) * FA_D + d) = pack_bf(o[nd][2] * i1, o[nd][3] * i1);
    }
}

// ---- elementwise -------------------------------------------------------------------------------------------------------

__global__ void relu2_k(bf* x, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * WG + threadIdx.x;
    if (i >= n) return;
    const float v = fmaxf(b2f(x[i]), 0.0f);
    x[i] = f2b(v * v);
}

__global__ void add_vec_k(bf* x, int64_t C, int64_t row0, int64_t n, const float* vec) {
    const int64_t i = (int64_t) blockIdx.x * WG + threadIdx.x;
    if (i >= n) return;
    const int64_t c = i % C;
    bf* p = x + row0 * C + i;
    *p = f2b(b2f(*p) + rb(vec[c]));
}

__global__ void add_k(bf* x, const bf* y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * WG + threadIdx.x;
    if (i < n) x[i] = f2b(b2f(x[i]) + b2f(y[i]));
}

__global__ void to_f32_k(const bf* x, float* o, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * WG + threadIdx.x;
    if (i < n) o[i] = b2f(x[i]);
}

__global__ void to_bf16_k(const float* x, bf* o, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * WG + threadIdx.x;
    if (i < n) o[i] = f2b(x[i]);
}

__device__ float block_sum(float v) {
    __shared__ float s[WG / 32];
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.0f;
    for (int i = 0; i < WG / 32; ++i) t += s[i];
    __syncthreads();
    return t;
}

// one block a voxel: F.normalize over the channels in float32, then (bf16) * sqrt(C) * gamma [+ SiLU]
__global__ void rms_ch_k(const bf* x, int64_t C, const float* gamma, float scale, int silu, bf* out) {
    const int64_t r = blockIdx.x;
    const bf* row = x + r * C;
    float v[8];
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int64_t i = (int64_t) j * WG + threadIdx.x;
        v[j] = i < C ? b2f(row[i]) : 0.0f;
        s += v[j] * v[j];
    }
    const float nrm = sqrtf(block_sum(s));
    const float den = fmaxf(nrm, 1e-12f);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int64_t i = (int64_t) j * WG + threadIdx.x;
        if (i < C) {
            float y = rb(v[j] / den);
            y = rb(y * scale);
            y = rb(y * gamma[i]);
            if (silu) y = y / (1.0f + __expf(-y));
            out[r * C + i] = f2b(y);
        }
    }
}

__global__ void pad_hw_k(const bf* x, int64_t T, int64_t H, int64_t W, int64_t C, int64_t top, int64_t left, int64_t Ho, int64_t Wo, bf* out) {
    const int64_t n = T * Ho * Wo * C;
    const int64_t i = (int64_t) blockIdx.x * WG + threadIdx.x;
    if (i >= n) return;
    const int64_t c = i % C;
    int64_t r = i / C;
    const int64_t w = r % Wo;
    r /= Wo;
    const int64_t h = r % Ho;
    const int64_t t = r / Ho;
    const int64_t hi = h - top, wi = w - left;
    out[i] = (hi >= 0 && hi < H && wi >= 0 && wi < W) ? x[((t * H + hi) * W + wi) * C + c] : f2b(0.0f);
}

__global__ void up2_k(const bf* x, int64_t N, int64_t H, int64_t W, int64_t C, bf* out) {
    const int64_t n = N * 4 * H * W * C;
    const int64_t i = (int64_t) blockIdx.x * WG + threadIdx.x;
    if (i >= n) return;
    const int64_t c = i % C;
    int64_t r = i / C;
    const int64_t w = r % (2 * W);
    r /= 2 * W;
    const int64_t h = r % (2 * H);
    const int64_t f = r / (2 * H);
    out[i] = x[((f * H + h / 2) * W + w / 2) * C + c];
}

__global__ void time_split_k(const bf* x, int64_t T, int64_t HW, int64_t C, bf* out) {
    const int64_t n = 2 * T * HW * C;
    const int64_t i = (int64_t) blockIdx.x * WG + threadIdx.x;
    if (i >= n) return;
    const int64_t c = i % C;
    int64_t r = i / C;
    const int64_t p = r % HW;
    const int64_t fo = r / HW;
    const int64_t t = fo / 2, half = fo % 2;
    out[i] = x[(t * HW + p) * 2 * C + half * C + c];
}

// out [To, Ho, Wo, Co]: mean over the group of expanded channels idx = o * G + j (idx = c * F + (it fs fs + ih fs + iw))
__global__ void avg_down_k(const bf* x, int64_t H, int64_t W, int64_t Ci, int64_t ft, int64_t fs, int64_t Co, int64_t To, int64_t Ho, int64_t Wo,
                           bf* out) {
    const int64_t n = To * Ho * Wo * Co;
    const int64_t i = (int64_t) blockIdx.x * WG + threadIdx.x;
    if (i >= n) return;
    const int64_t o = i % Co;
    int64_t r = i / Co;
    const int64_t wo = r % Wo;
    r /= Wo;
    const int64_t ho = r % Ho;
    const int64_t to = r / Ho;
    const int64_t F = ft * fs * fs, G = Ci * F / Co;
    float s = 0.0f;
    for (int64_t j = 0; j < G; ++j) {
        const int64_t idx = o * G + j;
        const int64_t c = idx / F, rem = idx % F;
        const int64_t it = rem / (fs * fs), ih = (rem / fs) % fs, iw = rem % fs;
        s += b2f(x[(((to * ft + it) * H + ho * fs + ih) * W + wo * fs + iw) * Ci + c]);
    }
    out[i] = f2b(s / (float) G);
}

// out [T ft - drop, H fs, W fs, Co]: channel j = o F + (it fs fs + ih fs + iw) of the repeated input is input channel j / R
__global__ void dup_up_k(const bf* x, int64_t H, int64_t W, int64_t Ci, int64_t ft, int64_t fs, int64_t Co, int64_t drop, int64_t To, bf* out) {
    const int64_t Ho = H * fs, Wo = W * fs;
    const int64_t n = To * Ho * Wo * Co;
    const int64_t i = (int64_t) blockIdx.x * WG + threadIdx.x;
    if (i >= n) return;
    const int64_t o = i % Co;
    int64_t r = i / Co;
    const int64_t wo = r % Wo;
    r /= Wo;
    const int64_t ho = r % Ho;
    const int64_t tf = r / Ho + drop;
    const int64_t t = tf / ft, it = tf % ft, h = ho / fs, ih = ho % fs, w = wo / fs, iw = wo % fs;
    const int64_t F = ft * fs * fs, R = Co * F / Ci;
    const int64_t j = o * F + (it * fs + ih) * fs + iw;
    out[i] = x[((t * H + h) * W + w) * Ci + j / R];
}

int flash_set[64] = {0};

}  // namespace

extern "C" {

int ns_cosmos3_flash(ns_gpu* g, const void* q, int64_t Sq, int64_t qs, const void* k, const void* v, int64_t Skv, int64_t kvs, int64_t Hq,
                     int64_t Hkv, int causal, int64_t row0, void* out) {
    if (Hkv <= 0 || Hq % Hkv) return ns_fail("ns_cosmos3_flash: query heads are not a multiple of the key/value heads");
    if (qs % 8 || kvs % 8) return ns_fail("ns_cosmos3_flash: rows of whole 16-byte groups (strides multiples of 8)");
    if (Sq <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    const size_t smem = (size_t) 2 * FA_BK * FA_LDK * sizeof(bf);
    if (g->dev >= 0 && g->dev < 64 && !flash_set[g->dev]) {
        NS_CU(cudaFuncSetAttribute(flash_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
        flash_set[g->dev] = 1;
    }
    dim3 grid((unsigned) ((Sq + FA_BQ - 1) / FA_BQ), (unsigned) Hq);
    const float scale_log2 = (1.0f / sqrtf((float) FA_D)) * 1.4426950408889634f;
    flash_k<<<grid, 128, smem, g->q>>>((const bf*) q, (const bf*) k, (const bf*) v, (bf*) out, (int) Sq, (int) Skv, (int) Hq, (int) Hkv, (long) qs,
                                       (long) kvs, causal, (long) row0, scale_log2);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_cosmos3_relu2(ns_gpu* g, void* x, int64_t n) {
    if (n <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    relu2_k<<<nb(n), WG, 0, g->q>>>((bf*) x, n);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_cosmos3_add_vec(ns_gpu* g, void* x, int64_t C, int64_t row0, int64_t rows, const float* vec) {
    const int64_t n = rows * C;
    if (n <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    add_vec_k<<<nb(n), WG, 0, g->q>>>((bf*) x, C, row0, n, vec);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_cosmos3_rms_ch(ns_gpu* g, const void* x, int64_t M, int64_t C, const float* gamma, int silu, void* out) {
    if (C > 8 * WG) return ns_fail("ns_cosmos3_rms_ch: more than 2048 channels");
    if (M <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    rms_ch_k<<<(unsigned) M, WG, 0, g->q>>>((const bf*) x, C, gamma, sqrtf((float) C), silu, (bf*) out);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_cosmos3_pad_hw(ns_gpu* g, const void* x, int64_t T, int64_t H, int64_t W, int64_t C, int64_t top, int64_t bottom, int64_t left,
                      int64_t right, void* out) {
    const int64_t Ho = H + top + bottom, Wo = W + left + right, n = T * Ho * Wo * C;
    if (n <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    pad_hw_k<<<nb(n), WG, 0, g->q>>>((const bf*) x, T, H, W, C, top, left, Ho, Wo, (bf*) out);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_cosmos3_up2(ns_gpu* g, const void* x, int64_t N, int64_t H, int64_t W, int64_t C, void* out) {
    const int64_t n = N * 4 * H * W * C;
    if (n <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    up2_k<<<nb(n), WG, 0, g->q>>>((const bf*) x, N, H, W, C, (bf*) out);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_cosmos3_time_split(ns_gpu* g, const void* x, int64_t T, int64_t H, int64_t W, int64_t C, void* out) {
    const int64_t n = 2 * T * H * W * C;
    if (n <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    time_split_k<<<nb(n), WG, 0, g->q>>>((const bf*) x, T, H * W, C, (bf*) out);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_cosmos3_avg_down(ns_gpu* g, const void* x, int64_t T, int64_t H, int64_t W, int64_t Ci, int64_t ft, int64_t fs, int64_t Co, void* out) {
    if (T % ft || H % fs || W % fs) return ns_fail("ns_cosmos3_avg_down: the volume is not a multiple of the factors");
    if ((Ci * ft * fs * fs) % Co) return ns_fail("ns_cosmos3_avg_down: the expanded channels are not a multiple of the output's");
    const int64_t To = T / ft, Ho = H / fs, Wo = W / fs, n = To * Ho * Wo * Co;
    if (n <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    avg_down_k<<<nb(n), WG, 0, g->q>>>((const bf*) x, H, W, Ci, ft, fs, Co, To, Ho, Wo, (bf*) out);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_cosmos3_dup_up(ns_gpu* g, const void* x, int64_t T, int64_t H, int64_t W, int64_t Ci, int64_t ft, int64_t fs, int64_t Co, int64_t drop,
                      void* out) {
    if ((Co * ft * fs * fs) % Ci) return ns_fail("ns_cosmos3_dup_up: the expanded channels are not a multiple of the input's");
    const int64_t To = T * ft - drop, n = To * H * fs * W * fs * Co;
    if (n <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    dup_up_k<<<nb(n), WG, 0, g->q>>>((const bf*) x, H, W, Ci, ft, fs, Co, drop, To, (bf*) out);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_cosmos3_add(ns_gpu* g, void* x, const void* y, int64_t n) {
    if (n <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    add_k<<<nb(n), WG, 0, g->q>>>((bf*) x, (const bf*) y, n);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_cosmos3_to_f32(ns_gpu* g, const void* x, float* out, int64_t n) {
    if (n <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    to_f32_k<<<nb(n), WG, 0, g->q>>>((const bf*) x, out, n);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_cosmos3_to_bf16(ns_gpu* g, const float* x, void* out, int64_t n) {
    if (n <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    to_bf16_k<<<nb(n), WG, 0, g->q>>>(x, (bf*) out, n);
    NS_LAUNCH_CHECK();
    return 0;
}

}  // extern "C"
