// expand.cu: H3's Q4_K and Q6_K matrices made 16 bits wide, a 256-value block a warp (silo.h). The shared nsd_dequant finds every
// value's block, scale and nibble for itself (64-bit divisions, a block's 16 header bytes read 256 times over); a warp
// here reads its block's 144 bytes once and each lane writes 8 values. The arithmetic a value goes through is the
// shared kernel's, so are the bits.
#include "ns.h"
#include "ns_internal.hpp"
#include "silo.h"
#include "silo.hpp"

namespace {

__device__ __forceinline__ void scale_min(int j, const uint8_t* q, int* d, int* m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// Q4_K: half d, half dmin, scales[12], qs[128]. Lane = group (0..3) * 8 + word: 4 bytes of the group's 32, their low
// nibbles the group's first 32 values, the high ones its second 32
template <class T> __global__ void expand_q4k_k(const uint8_t* __restrict__ src, int blocks, T* __restrict__ out) {
    const int sb = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (sb >= blocks) return;
    const uint8_t* b = src + (int64_t) sb * 144;
    const uint32_t dd = *(const uint32_t*) b;
    const float d = __half2float(__ushort_as_half((uint16_t) dd)), dmin = __half2float(__ushort_as_half((uint16_t) (dd >> 16)));
    const int grp = lane >> 3, w = lane & 7;
    const uint32_t q = ((const uint32_t*) (b + 16))[grp * 8 + w];
    T* o = out + (int64_t) sb * 256 + grp * 64 + w * 4;
#pragma unroll
    for (int hlf = 0; hlf < 2; ++hlf) {
        int s, m;
        scale_min(grp * 2 + hlf, b + 4, &s, &m);
        const uint32_t n = (q >> (4 * hlf)) & 0x0F0F0F0Fu;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = d * (float) s * (float) ((n >> (8 * i)) & 0xFF) - dmin * (float) m;
        *reinterpret_cast<uint2*>(o + hlf * 32) = make_uint2(Ty<T>::pack(v[0], v[1]), Ty<T>::pack(v[2], v[3]));
    }
}

__device__ __forceinline__ uint32_t load2x16(const uint8_t* p) { return (uint32_t) ((const uint16_t*) p)[0] | ((uint32_t) ((const uint16_t*) p)[1] << 16); }

// Q6_K: ql[128], qh[64], int8 scales[16], half d - 210 bytes, so only 2-aligned. Lane = half (0..1) * 16 + pair (0..1) * 8
// + word: 4 bytes of ql hold 4 values of quarter `pair` (low nibbles) and 4 of quarter `pair` + 2 (high ones), the same
// word of qh the top two bits of every quarter's
template <class T> __global__ void expand_q6k_k(const uint8_t* __restrict__ src, int blocks, T* __restrict__ out) {
    const int sb = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (sb >= blocks) return;
    const uint8_t* b = src + (int64_t) sb * 210;
    const float d = __half2float(*(const __half*) (b + 208));
    const int half = lane >> 4, pair = (lane >> 3) & 1, w = lane & 7;
    const uint32_t ql = load2x16(b + half * 64 + pair * 32 + w * 4), qh = load2x16(b + 128 + half * 32 + w * 4);
    T* o = out + (int64_t) sb * 256 + half * 128 + w * 4;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int quad = pair + 2 * j;
        const float s = (float) ((const int8_t*) (b + 192))[half * 8 + quad * 2 + (w >> 2)];
        const uint32_t n = ((ql >> (4 * j)) & 0x0F0F0F0Fu) | (((qh >> (2 * quad)) & 0x03030303u) << 4);
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = d * s * (float) ((int) ((n >> (8 * i)) & 0xFF) - 32);
        *reinterpret_cast<uint2*>(o + quad * 32) = make_uint2(Ty<T>::pack(v[0], v[1]), Ty<T>::pack(v[2], v[3]));
    }
}

}  // namespace

extern "C" int ns_video_h3_silo_expand(int dev, void* stream, const void* src, int qtype, int64_t n, void* out, int dt) {
    if ((qtype != 12 && qtype != 14) || n % 256 || n <= 0 || n / 256 > INT32_MAX || (dt != 1 && dt != 2)) return 1;
    if (((uintptr_t) src & 3) || ((uintptr_t) out & 7)) return 1;
    NS_CU(cudaSetDevice(dev));
    const int blocks = (int) (n / 256);
    const unsigned grid = (unsigned) ((blocks + 7) / 8);
    const auto* q = (const uint8_t*) src;
    auto st = (cudaStream_t) stream;
    if (qtype == 12) {
        if (dt == 2) expand_q4k_k<__nv_bfloat16><<<grid, 256, 0, st>>>(q, blocks, (__nv_bfloat16*) out);
        else expand_q4k_k<__half><<<grid, 256, 0, st>>>(q, blocks, (__half*) out);
    } else {
        if (dt == 2) expand_q6k_k<__nv_bfloat16><<<grid, 256, 0, st>>>(q, blocks, (__nv_bfloat16*) out);
        else expand_q6k_k<__half><<<grid, 256, 0, st>>>(q, blocks, (__half*) out);
    }
    NS_LAUNCH_CHECK();
    return 0;
}
