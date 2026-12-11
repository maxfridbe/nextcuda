// sjkv.cuh: llamAmpere's SJ-KVaRN 4/4 sealed attention cache, read in place by the attention kernels (qw4.cu seals it).
// Every row is in the Hadamard-rotated domain (the 256-point orthonormal transform: q . k = Hq . Hk, the output
// rotated back once): positions below SJ_S in the half sink, the sealed groups of SJ_G positions past it as records
// (one per KV head), the newer ones in a half ring of R rows (position p at row p % R). A record: K codes [G][D/2],
// V codes [G][D/2] (value d in the low nibble of byte d/2 when d is even), then half k_scale[D], k_zero[D], k_tok[G],
// v_ch[D], v_scale[G], v_zero[G]; K[t][d] = (code * k_scale[d] + k_zero[d]) * k_tok[t],
// V[t][d] = (code * v_scale[t] + v_zero[t]) * v_ch[d]. A 32-key tile lies in one of the three (SJ_S, SJ_G multiples of 32).
#pragma once
#include <cuda_fp16.h>
#include <cstdint>

constexpr int SJ_D = 256, SJ_G = 128, SJ_S = 128, SJ_MARGIN = 16;
constexpr int SJ_KP = 0, SJ_VP = SJ_G * SJ_D / 2, SJ_KS = SJ_G * SJ_D, SJ_KZ = SJ_KS + 2 * SJ_D, SJ_KT = SJ_KZ + 2 * SJ_D,
              SJ_VC = SJ_KT + 2 * SJ_G, SJ_VS = SJ_VC + 2 * SJ_D, SJ_VZ = SJ_VS + 2 * SJ_G, SJ_REC = SJ_VZ + 2 * SJ_G;
static_assert(SJ_REC == 35072 && SJ_KS % 16 == 0 && SJ_KZ % 16 == 0 && SJ_VC % 16 == 0, "record layout");

// a layer's sealed cache (rec null: not one)
struct SjView {
    const uint8_t* rec;
    const __half* rk;
    const __half* rv;
    const __half* sk;
    const __half* sv;
    const int32_t* sealed;
    int64_t R;
    int Hkv;
    // the records' scales mirrored in VRAM, [group][KV head] of SJ_HDR bytes (record bytes SJ_KS..SJ_REC; null: none):
    // records in host memory read only their codes over the bus, not a group's 1.5 KB of scales again every key
    const uint8_t* hdr = nullptr;
    // a hot pool of the records' codes in VRAM (with hdr): cell c holds a token's K codes then V codes, [c][Hkv][SJ_D],
    // pmap[p] position p's cell - filled for a pass's selections before the attention reads them (qw4.cu sj_pool_*)
    const uint8_t* pool = nullptr;
    const int32_t* pmap = nullptr;
};

constexpr int SJ_HDR = SJ_REC - SJ_KS;

// where record (g, h)'s scales are read: base + SJ_KS etc., the VRAM mirror's when there is one
__device__ __forceinline__ const uint8_t* sj_hbase(const SjView& s, const uint8_t* r, int64_t g, int64_t h) {
    return s.hdr ? s.hdr + ((size_t) g * s.Hkv + h) * SJ_HDR - SJ_KS : r;
}

// the sealed end: positions below it and past the sink are in records
__device__ __forceinline__ int64_t sj_end(const SjView& s) {
    return SJ_S + (int64_t) *s.sealed * SJ_G;
}

__device__ __forceinline__ void sj_h8(const __half* p, float* f) {
    const uint4 u = *reinterpret_cast<const uint4*>(p);
    const __half2* h = reinterpret_cast<const __half2*>(&u);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 x = __half22float2(h[j]);
        f[2 * j] = x.x;
        f[2 * j + 1] = x.y;
    }
}

// values 8 c8 .. 8 c8 + 7 of K (or V) row p of KV head h
template <bool V>
__device__ __forceinline__ void sj_row8(const SjView& s, int64_t h, int64_t p, int c8, int64_t se, float* f) {
    if (p < SJ_S) {
        sj_h8((V ? s.sv : s.sk) + ((size_t) h * SJ_S + p) * SJ_D + c8 * 8, f);
        return;
    }
    if (p >= se) {
        sj_h8((V ? s.rv : s.rk) + ((size_t) h * s.R + p % s.R) * SJ_D + c8 * 8, f);
        return;
    }
    const int64_t g = (p - SJ_S) / SJ_G;
    const int t = (int) ((p - SJ_S) % SJ_G);
    const uint8_t* r = s.rec + ((size_t) g * s.Hkv + h) * SJ_REC;
    const uint32_t c = *reinterpret_cast<const uint32_t*>(r + (V ? SJ_VP : SJ_KP) + t * (SJ_D / 2) + c8 * 4);
    float a[8];
    if (!V) {
        float z[8];
        sj_h8(reinterpret_cast<const __half*>(r + SJ_KS) + c8 * 8, a);
        sj_h8(reinterpret_cast<const __half*>(r + SJ_KZ) + c8 * 8, z);
        const float tok = __half2float(reinterpret_cast<const __half*>(r + SJ_KT)[t]);
#pragma unroll
        for (int j = 0; j < 8; ++j) f[j] = fmaf((float) ((c >> (4 * j)) & 15u), a[j], z[j]) * tok;
    } else {
        sj_h8(reinterpret_cast<const __half*>(r + SJ_VC) + c8 * 8, a);
        const float sc = __half2float(reinterpret_cast<const __half*>(r + SJ_VS)[t]), zp = __half2float(reinterpret_cast<const __half*>(r + SJ_VZ)[t]);
#pragma unroll
        for (int j = 0; j < 8; ++j) f[j] = fmaf((float) ((c >> (4 * j)) & 15u), sc, zp) * a[j];
    }
}

// value d of V row p of KV head h
__device__ __forceinline__ float sj_v1(const SjView& s, int64_t h, int64_t p, int d, int64_t se) {
    if (p < SJ_S) return __half2float(s.sv[((size_t) h * SJ_S + p) * SJ_D + d]);
    if (p >= se) return __half2float(s.rv[((size_t) h * s.R + p % s.R) * SJ_D + d]);
    const int64_t g = (p - SJ_S) / SJ_G;
    const int t = (int) ((p - SJ_S) % SJ_G);
    const uint8_t* r = s.rec + ((size_t) g * s.Hkv + h) * SJ_REC;
    const unsigned c = (r[SJ_VP + t * (SJ_D / 2) + d / 2] >> (4 * (d & 1))) & 15u;
    const float sc = __half2float(reinterpret_cast<const __half*>(r + SJ_VS)[t]), zp = __half2float(reinterpret_cast<const __half*>(r + SJ_VZ)[t]);
    return fmaf((float) c, sc, zp) * __half2float(reinterpret_cast<const __half*>(r + SJ_VC)[d]);
}
