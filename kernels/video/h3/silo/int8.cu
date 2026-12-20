// int8.cu: what stands on either side of H3's int8 ConvRot products (silo.h): the activations rotated and quantized in
// one pass, the int32 sums scaled into the activations' type. The product itself stays cuBLASLt's.
//
// The shared path copies the activations to half, multiplies every 256 of them by the Hadamard matrix as a GEMM, then
// reads the half result twice to quantize it. The matrix is H4 (x) H4 (x) H4 (x) H4 / 16 with H4[i][j] = -1 where
// i + j = 3, else 1: four radix-4 passes of "the sum less twice my mirror", 5 additions a 4-tuple, in float32.
#include "ns.h"
#include "ns_internal.hpp"
#include "silo.h"
#include "silo.hpp"

namespace {

__device__ __forceinline__ void h4(float& a, float& b, float& c, float& d) {
    const float s = (a + b) + (c + d), a0 = a, b0 = b;
    a = s - 2.0f * d;
    b = s - 2.0f * c;
    c = s - 2.0f * b0;
    d = s - 2.0f * a0;
}

constexpr int G = 256;      // a rotation group
constexpr int BATCH = 8;    // groups a pass of the block holds in shared memory
constexpr int THR = 256;    // 2 radix-4 butterflies a thread and stage (BATCH * 64 over THR)

// Row blockIdx.x of x [rows, K] -> q [rows, K] int8 and its scale, the row rotated in groups of 256 first. MAXB: the
// most batches a row has (K <= MAXB * 2048); a thread keeps its 8 values of every batch in registers until the row's
// largest is known.
template <class T, int MAXB> __global__ void rotate_quant_k(const T* __restrict__ x, int K, int8_t* __restrict__ q, float* __restrict__ scale) {
    __shared__ float sh[2][BATCH * G];
    __shared__ float red[THR / 32];
    const int t = threadIdx.x, groups = K / G, batches = (groups + BATCH - 1) / BATCH;
    const int64_t r = blockIdx.x;
    const T* xr = x + r * K;
    float v[MAXB][8];
    float m = 0.0f;
#pragma unroll
    for (int b = 0; b < MAXB; ++b) {
        if (b >= batches) break;
        // the batch's group of this thread: 32 threads a group, 2 of its 64 butterflies each
        const int g = t >> 5, u = t & 31;
        const bool on = b * BATCH + g < groups;
        float(*s)[BATCH * G] = sh;
        if (on) {
            // stride 64, two neighbours at once from the row
            const uint32_t* w = (const uint32_t*) (xr + (b * BATCH + g) * G) + u;
            const float2 p0 = Ty<T>::unpack(w[0]), p1 = Ty<T>::unpack(w[32]), p2 = Ty<T>::unpack(w[64]), p3 = Ty<T>::unpack(w[96]);
            float a0 = p0.x, b0 = p1.x, c0 = p2.x, d0 = p3.x, a1 = p0.y, b1 = p1.y, c1 = p2.y, d1 = p3.y;
            h4(a0, b0, c0, d0);
            h4(a1, b1, c1, d1);
            float* o = s[0] + g * G + u * 2;
            o[0] = a0; o[64] = b0; o[128] = c0; o[192] = d0;
            o[1] = a1; o[65] = b1; o[129] = c1; o[193] = d1;
        }
        __syncthreads();
        if (on) {
            // stride 16: butterfly (hi, lo): hi * 64 + lo, lo < 16
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int j = u * 2 + i, at = g * G + (j >> 4) * 64 + (j & 15);
                float a = s[0][at], bb = s[0][at + 16], c = s[0][at + 32], d = s[0][at + 48];
                h4(a, bb, c, d);
                s[1][at] = a; s[1][at + 16] = bb; s[1][at + 32] = c; s[1][at + 48] = d;
            }
        }
        __syncthreads();
        if (on) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int j = u * 2 + i, at = g * G + (j >> 2) * 16 + (j & 3);
                float a = s[1][at], bb = s[1][at + 4], c = s[1][at + 8], d = s[1][at + 12];
                h4(a, bb, c, d);
                s[0][at] = a; s[0][at + 4] = bb; s[0][at + 8] = c; s[0][at + 12] = d;
            }
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int at = g * G + (u * 2 + i) * 4;
            float a = 0, bb = 0, c = 0, d = 0;
            if (on) {
                a = s[0][at]; bb = s[0][at + 1]; c = s[0][at + 2]; d = s[0][at + 3];
                h4(a, bb, c, d);
            }
            v[b][i * 4] = a * 0.0625f; v[b][i * 4 + 1] = bb * 0.0625f; v[b][i * 4 + 2] = c * 0.0625f; v[b][i * 4 + 3] = d * 0.0625f;
#pragma unroll
            for (int k = 0; k < 4; ++k) m = fmaxf(m, fabsf(v[b][i * 4 + k]));
        }
        __syncthreads();
    }
    // the row's largest: over the warp, then over the warps
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
    if ((t & 31) == 0) red[t >> 5] = m;
    __syncthreads();
    m = 0.0f;
#pragma unroll
    for (int i = 0; i < THR / 32; ++i) m = fmaxf(m, red[i]);
    const float sc = fmaxf(m / 127.0f, 1e-30f), inv = 1.0f / sc;
    if (t == 0) scale[r] = sc;
#pragma unroll
    for (int b = 0; b < MAXB; ++b) {
        if (b >= batches || b * BATCH + (t >> 5) >= groups) break;
        uint32_t w[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            w[i] = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) w[i] |= ((uint32_t) __float2int_rn(v[b][i * 4 + k] * inv) & 0xFFu) << (8 * k);
        }
        *reinterpret_cast<uint2*>(q + r * K + (int64_t) (b * BATCH + (t >> 5)) * G + (t & 31) * 8) = make_uint2(w[0], w[1]);
    }
}

// out[r, n] = acc[r, n] * xs[r] * ws[n]: a block a run of 2,048 columns of a row, 8 a thread
template <class T> __global__ void scale_out_k(const int32_t* __restrict__ acc, int N, const float* __restrict__ xs, const float* __restrict__ ws, T* __restrict__ out) {
    const int64_t r = blockIdx.y;
    const int n = (blockIdx.x * 256 + threadIdx.x) * 8;
    if (n >= N) return;
    const int4* a = (const int4*) (acc + r * N + n);
    const float4* w = (const float4*) (ws + n);
    const float s = xs[r];
    const int4 a0 = a[0], a1 = a[1];
    const float4 w0 = w[0], w1 = w[1];
    *reinterpret_cast<uint4*>(out + r * N + n) =
        make_uint4(Ty<T>::pack((float) a0.x * s * w0.x, (float) a0.y * s * w0.y), Ty<T>::pack((float) a0.z * s * w0.z, (float) a0.w * s * w0.w),
                   Ty<T>::pack((float) a1.x * s * w1.x, (float) a1.y * s * w1.y), Ty<T>::pack((float) a1.z * s * w1.z, (float) a1.w * s * w1.w));
}

template <class T> void launch_rotate(const void* x, int rows, int K, int8_t* q, float* scale, cudaStream_t st) {
    if (K <= 3 * BATCH * G) rotate_quant_k<T, 3><<<rows, THR, 0, st>>>((const T*) x, K, q, scale);
    else rotate_quant_k<T, 7><<<rows, THR, 0, st>>>((const T*) x, K, q, scale);
}

}  // namespace

extern "C" int ns_video_h3_silo_rotate_quant(int dev, void* stream, const void* x, int dt, int64_t rows, int64_t K, int group, int8_t* q, float* scale) {
    if (group != G || K % G || K <= 0 || K > 7 * BATCH * G || rows <= 0 || rows > 65535 || (dt != 1 && dt != 2)) return 1;
    if (((uintptr_t) x & 3) || ((uintptr_t) q & 7)) return 1;
    NS_CU(cudaSetDevice(dev));
    if (dt == 2) launch_rotate<__nv_bfloat16>(x, (int) rows, (int) K, q, scale, (cudaStream_t) stream);
    else launch_rotate<__half>(x, (int) rows, (int) K, q, scale, (cudaStream_t) stream);
    NS_LAUNCH_CHECK();
    return 0;
}

extern "C" int ns_video_h3_silo_scale_out(int dev, void* stream, const int32_t* acc, int64_t rows, int64_t N, const float* xs, const float* ws, void* out, int dt) {
    if (N % 8 || N <= 0 || N > (1 << 24) || rows <= 0 || rows > 65535 || (dt != 1 && dt != 2)) return 1;
    if (((uintptr_t) acc & 15) || ((uintptr_t) ws & 15) || ((uintptr_t) out & 15)) return 1;
    NS_CU(cudaSetDevice(dev));
    const dim3 grid((unsigned) ((N + 2047) / 2048), (unsigned) rows);
    if (dt == 2) scale_out_k<__nv_bfloat16><<<grid, 256, 0, (cudaStream_t) stream>>>(acc, (int) N, xs, ws, (__nv_bfloat16*) out);
    else scale_out_k<__half><<<grid, 256, 0, (cudaStream_t) stream>>>(acc, (int) N, xs, ws, (__half*) out);
    NS_LAUNCH_CHECK();
    return 0;
}
