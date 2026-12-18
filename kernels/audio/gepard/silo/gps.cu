// gps.cu: Gepard's silo (gps.h) - a frame's step as one CUDA graph: the backbone's layers as five launches each (the
// norm read into the product, SwiGLU taken out of the gate / up product, q / k norm + rotary positions + the cache's
// store in one kernel, the scores, the softmax with the gated sum), every position read from device memory, so the graph
// captured once serves every step of every request.
//
// Origin: nextsycl's gps.cpp (its product FireRedTTS3's silo's, itself from Qwen3-TTS's q3s.cpp), written anew for CUDA:
// its sub-groups of 16 are warps of 32, its SYCL command graph a captured CUDA graph (kernels/ns/ns.cu's pattern).
#include "ns.h"
#include "ns_internal.hpp"
#include "gps.h"

#include <cuda_fp16.h>
#include <cmath>

namespace {

__device__ inline float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ inline float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// a block's sum / max (blockDim.x a multiple of 32); every thread gets it
__device__ float block_sum(float v, float* part) {
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) part[wi] = v;
    __syncthreads();
    return warp_sum(lane < nw ? part[lane] : 0.0f);
}
__device__ float block_max(float v, float* part) {
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) part[wi] = v;
    __syncthreads();
    return warp_max(lane < nw ? part[lane] : -INFINITY);
}

// ---- the decode's product. A block of 8 warps; each warp R output rows (a block of rows) over a share of K: KS warps
// split a block's K (interleaved chunks of 32 * V), their sums merged through shared memory. Its lanes read V = 8 half
// weights at a time (16 bytes), x's V values once for all R rows. NORM: each x row's 1 / rms reduced over the thread
// block first, the row read normed (x * inv * weight); SWIGLU: the block is R/2 gate rows and their R/2 up rows, the
// output silu(gate) * up.
constexpr int NSG = 8, WS = 32, V = 8;
constexpr int64_t KMAX_NORM = 2048;  // the widest normed input (the backbone's hidden)

template <int MM, int R>
__global__ void gemv_k(const float* x, int M, int64_t K, const __half* w, int64_t N, const float* bias, float* out, int64_t ldo, int flags,
                       const float* norm_w, float eps, int KS) {
    constexpr int RH = R / 2;
    __shared__ float red[NSG * MM * R];
    __shared__ float inv[MM];
    __shared__ float part[32];
    const bool norm = flags & NS_GPS_NORM, acc = flags & NS_GPS_ACC, swiglu = flags & NS_GPS_SWIGLU;
    const int64_t Nh = N / 2;
    const int per_wg = NSG / KS;
    const int64_t step = (int64_t) KS * WS * V;
    const int lane = threadIdx.x & 31, sgi = threadIdx.x >> 5;
    const int ks = sgi % KS, rp = sgi / KS;
    const int64_t blk = (int64_t) blockIdx.x * per_wg + rp;
    float iv[MM];
#pragma unroll
    for (int m = 0; m < MM; ++m) iv[m] = 1.0f;
    if (norm) {
        // each row's 1 / rms over the block (4 floats a thread at a time)
        const int li = threadIdx.x;
        for (int m = 0; m < M; ++m) {
            float ss = 0.0f;
            for (int64_t k = (int64_t) li * 4; k < K; k += WS * NSG * 4) {
                const float4 v = *reinterpret_cast<const float4*>(x + m * K + k);
                ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
            ss = block_sum(ss, part);
            if (li == 0) inv[m] = rsqrtf(ss / (float) K + eps);
        }
        __syncthreads();
#pragma unroll
        for (int m = 0; m < MM; ++m) iv[m] = m < M ? inv[m] : 1.0f;
    }
    // the block's rows (clamped: rows past the end compute a copy, not written)
    int64_t rows[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (swiglu) {
            const int64_t n = blk * RH + (r % RH) < Nh - 1 ? blk * RH + (r % RH) : Nh - 1;
            rows[r] = r < RH ? n : n + Nh;
        } else {
            rows[r] = blk * R + r < N - 1 ? blk * R + r : N - 1;
        }
    }
    float a[MM][R];
#pragma unroll
    for (int m = 0; m < MM; ++m)
#pragma unroll
        for (int r = 0; r < R; ++r) a[m][r] = 0.0f;
    for (int64_t k = ((int64_t) ks * WS + lane) * V; k < K; k += step) {
        float xv[MM][V];
#pragma unroll
        for (int m = 0; m < MM; ++m) {
            if (m < M) {
#pragma unroll
                for (int i = 0; i < V; i += 4) {
                    const float4 x4 = *reinterpret_cast<const float4*>(x + m * K + k + i);
                    xv[m][i] = x4.x;
                    xv[m][i + 1] = x4.y;
                    xv[m][i + 2] = x4.z;
                    xv[m][i + 3] = x4.w;
                }
            }
        }
        if (norm) {
#pragma unroll
            for (int i = 0; i < V; i += 4) {
                const float4 n4 = *reinterpret_cast<const float4*>(norm_w + k + i);
#pragma unroll
                for (int m = 0; m < MM; ++m) {
                    xv[m][i] = n4.x * (xv[m][i] * iv[m]);
                    xv[m][i + 1] = n4.y * (xv[m][i + 1] * iv[m]);
                    xv[m][i + 2] = n4.z * (xv[m][i + 2] * iv[m]);
                    xv[m][i + 3] = n4.w * (xv[m][i + 3] * iv[m]);
                }
            }
        }
        uint4 wraw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) wraw[r] = *reinterpret_cast<const uint4*>(w + rows[r] * K + k);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const __half* wv = reinterpret_cast<const __half*>(&wraw[r]);
#pragma unroll
            for (int m = 0; m < MM; ++m) {
                if (m < M) {
                    float s = 0.0f;
#pragma unroll
                    for (int i = 0; i < V; ++i) s += __half2float(wv[i]) * xv[m][i];
                    a[m][r] += s;
                }
            }
        }
    }
    // the lanes' sums, then the K shares' through shared memory
#pragma unroll
    for (int m = 0; m < MM; ++m)
#pragma unroll
        for (int r = 0; r < R; ++r) a[m][r] = warp_sum(a[m][r]);
    if (KS > 1) {
        if (lane == 0) {
#pragma unroll
            for (int m = 0; m < MM; ++m)
#pragma unroll
                for (int r = 0; r < R; ++r) red[(sgi * MM + m) * R + r] = a[m][r];
        }
        __syncthreads();
        if (ks == 0 && lane == 0) {
#pragma unroll
            for (int m = 0; m < MM; ++m)
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float s = 0.0f;
                    for (int j = 0; j < KS; ++j) s += red[((sgi + j) * MM + m) * R + r];
                    a[m][r] = s;
                }
        }
    }
    if (ks != 0 || lane != 0) return;
#pragma unroll
    for (int m = 0; m < MM; ++m) {
        if (m >= M) continue;
        if (swiglu) {
#pragma unroll
            for (int r = 0; r < RH; ++r) {
                const int64_t n = blk * RH + r;
                if (n >= Nh) continue;
                float gt = a[m][r], up = a[m][r + RH];
                if (bias) {
                    gt += bias[rows[r]];
                    up += bias[rows[r + RH]];
                }
                float* o = out + m * ldo + n;
                const float v = gt / (1.0f + expf(-gt)) * up;
                *o = acc ? *o + v : v;
            }
        } else {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int64_t n = blk * R + r;
                if (n >= N) continue;
                const float v = a[m][r] + (bias ? bias[n] : 0.0f);
                float* o = out + m * ldo + n;
                *o = acc ? *o + v : v;
            }
        }
    }
}

// K shares a block: enough warps in flight for a narrow product (about 2,048 of them), each share at least one chunk
// of 32 * V
int k_shares(int64_t blocks, int64_t K) {
    int ks = 1;
    while (ks < NSG && blocks * ks < 2048 && K / ((int64_t) (ks * 2) * WS * V) >= 1) ks *= 2;
    return ks;
}

// ---- the attention of the one row (ns_gps_attn): three kernels, the position read from device memory
constexpr int HD = 256;  // a head's width
constexpr int HALF = HD / 2;

// 1. each query and key head normed and rotated in place (a block of 128 a head: thread i holds the pair i, i + 128);
// the key heads, and their values, stored at the position
__global__ void norm_rope_store_k(float* qkv, int64_t H, int64_t Hkv, const float* q_norm, const float* k_norm, float eps, const float* inv_freq,
                                  const int32_t* pos, __half* kh, __half* vh, int64_t T) {
    __shared__ float part[32];
    const int64_t hd = blockIdx.x;
    const int i = threadIdx.x;
    const bool is_q = hd < H;
    float* p = is_q ? qkv + hd * HD : qkv + 2 * H * HD + (hd - H) * HD;
    const float* w = is_q ? q_norm : k_norm;
    const float a0 = p[i], b0 = p[i + HALF];
    const float ss = block_sum(a0 * a0 + b0 * b0, part);
    const float inv = rsqrtf(ss / (float) HD + eps);
    const float a = a0 * inv * w[i], b = b0 * inv * w[i + HALF];
    const int32_t ps = *pos;
    const float ang = (float) ps * inv_freq[i], c = cosf(ang), s = sinf(ang);
    const float ra = a * c - b * s, rb = b * c + a * s;
    p[i] = ra;
    p[i + HALF] = rb;
    if (!is_q) {
        const int64_t kvh = hd - H;
        const float* v = qkv + 2 * H * HD + Hkv * HD + kvh * HD;
        const int64_t at = (kvh * T + ps) * HD;
        kh[at + i] = __float2half(ra);
        kh[at + i + HALF] = __float2half(rb);
        vh[at + i] = __float2half(v[i]);
        vh[at + i + HALF] = __float2half(v[i + HALF]);
    }
}

// 2. the scores of each query head against positions 0..*pos (a thread each; the rest of the capacity idle)
__global__ void scores_k(const float* qkv, int64_t G, const __half* kh, const int32_t* pos, int64_t T, float scale, float* part, int64_t n) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    const int64_t h = id / T, t = id % T;
    if (t > *pos) return;
    const float* q = qkv + h * HD;
    const __half* k = kh + ((h / G) * T + t) * HD;
    float acc = 0.0f;
    for (int d = 0; d < HD; d += 8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(k + d);
        const __half* k8 = reinterpret_cast<const __half*>(&raw);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc += q[d + j] * __half2float(k8[j]);
    }
    part[id] = acc * scale;
}

// 3. softmax and the weighted sum, gated: a block of 256 a query head (its threads the output's features)
__global__ void softmax_sum_k(const float* qkv, int64_t H, int64_t G, const __half* vh, const int32_t* pos, int64_t T, float* part, float* out) {
    __shared__ float red[32];
    const int64_t h = blockIdx.x, d = threadIdx.x;
    const int64_t n = *pos + 1;
    float* row = part + h * T;
    float mx = -INFINITY;
    for (int64_t t = d; t < n; t += HD) mx = fmaxf(mx, row[t]);
    mx = block_max(mx, red);
    float sum = 0.0f;
    for (int64_t t = d; t < n; t += HD) {
        const float p = expf(row[t] - mx);
        row[t] = p;
        sum += p;
    }
    sum = block_sum(sum, red);
    __syncthreads();  // every probability written before any thread reads the row
    const __half* v = vh + (h / G) * T * HD + d;
    float acc = 0.0f;
    for (int64_t t = 0; t < n; ++t) acc += row[t] * __half2float(v[t * HD]);
    const float gt = qkv[H * HD + h * HD + d];
    out[h * HD + d] = acc / sum / (1.0f + expf(-gt));
}

__global__ void pos_add_k(int32_t* pos, int32_t n) {
    *pos += n;
}

}  // namespace

extern "C" {

int ns_gps_supported(int64_t head, int64_t group, int64_t k) {
    return head == HD && group >= 1 && group <= 8 && k % 256 == 0;
}

int ns_gps_gemv(ns_gpu* g, const float* x, int64_t M, int64_t K, const void* w, int64_t N, const float* bias, float* out, int64_t ldo, int flags,
                const float* norm_w, float eps) {
    if (M <= 0 || N <= 0) return 0;
    if (M > 8 || K % 256 != 0) return ns_fail("ns_gps_gemv: at most 8 rows, K a multiple of 256");
    if ((flags & NS_GPS_NORM) && (K > KMAX_NORM || !norm_w)) return ns_fail("ns_gps_gemv: a normed input of at most 2,048");
    if ((flags & NS_GPS_SWIGLU) && N % 2) return ns_fail("ns_gps_gemv: SwiGLU takes an even number of rows");
    NS_CU(cudaSetDevice(g->dev));
    constexpr int R = 2;
    const int64_t blocks = (flags & NS_GPS_SWIGLU) ? (N / 2 + R / 2 - 1) / (R / 2) : (N + R - 1) / R;
    const int ks = k_shares(blocks, K);
    const int per_wg = NSG / ks;
    const unsigned grid = (unsigned) ((blocks + per_wg - 1) / per_wg);
#define GPS_GEMV(MM) gemv_k<MM, R><<<grid, WS * NSG, 0, g->q>>>(x, (int) M, K, (const __half*) w, N, bias, out, ldo, flags, norm_w, eps, ks)
    if (M == 1) GPS_GEMV(1);
    else if (M == 2) GPS_GEMV(2);
    else GPS_GEMV(8);
#undef GPS_GEMV
    NS_LAUNCH_CHECK();
    return 0;
}

int64_t ns_gps_attn_scratch(int64_t H, int64_t T) {
    return H * T;
}

int ns_gps_attn(ns_gpu* g, float* qkv, int64_t H, int64_t Hkv, const float* q_norm, const float* k_norm, float eps, const float* inv_freq,
                const int32_t* pos, void* kc, void* vc, int64_t T, float* part, float* out) {
    if (Hkv <= 0 || H % Hkv) return ns_fail("ns_gps_attn: query heads a multiple of the key heads");
    NS_CU(cudaSetDevice(g->dev));
    const int64_t G = H / Hkv;
    __half* kh = (__half*) kc;
    __half* vh = (__half*) vc;
    norm_rope_store_k<<<(unsigned) (H + Hkv), HALF, 0, g->q>>>(qkv, H, Hkv, q_norm, k_norm, eps, inv_freq, pos, kh, vh, T);
    NS_LAUNCH_CHECK();
    scores_k<<<(unsigned) ((H * T + 255) / 256), 256, 0, g->q>>>(qkv, G, kh, pos, T, 1.0f / sqrtf((float) HD), part, H * T);
    NS_LAUNCH_CHECK();
    softmax_sum_k<<<(unsigned) H, HD, 0, g->q>>>(qkv, H, G, vh, pos, T, part, out);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_gps_pos_add(ns_gpu* g, int32_t* pos, int32_t n) {
    NS_CU(cudaSetDevice(g->dev));
    pos_add_k<<<1, 1, 0, g->q>>>(pos, n);
    NS_LAUNCH_CHECK();
    return 0;
}

// the stream's work between begin and end captured (not run), instantiated, replayed by launch; `graph` is a marker
// (the capture lives on the stream)
int ns_gps_graph_begin(ns_gpu* g, void** graph) {
    NS_CU(cudaSetDevice(g->dev));
    NS_CU(cudaStreamBeginCapture(g->q, cudaStreamCaptureModeThreadLocal));
    *graph = (void*) g;
    return 0;
}

int ns_gps_graph_end(ns_gpu* g, void* graph, void** exec) {
    (void) graph;
    NS_CU(cudaSetDevice(g->dev));
    cudaGraph_t gr = nullptr;
    NS_CU(cudaStreamEndCapture(g->q, &gr));
    cudaGraphExec_t ex = nullptr;
    const cudaError_t e = cudaGraphInstantiate(&ex, gr, 0);
    cudaGraphDestroy(gr);
    if (e != cudaSuccess) return ns_cuda(e, "cudaGraphInstantiate");
    *exec = (void*) ex;
    return 0;
}

int ns_gps_graph_launch(ns_gpu* g, void* exec) {
    NS_CU(cudaSetDevice(g->dev));
    NS_CU(cudaGraphLaunch((cudaGraphExec_t) exec, g->q));
    return 0;
}

void ns_gps_graph_free(void* exec) {
    if (exec) cudaGraphExecDestroy((cudaGraphExec_t) exec);
}

}  // extern "C"
