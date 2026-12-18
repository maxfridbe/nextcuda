// spk.cu: the speaker encoders' kernels (spk.h, ns_audio_spk_*), shared by the speech engines whose encoder runs on the
// card (CAM++: FireRedTTS3, Ming-3.0-tts; ECAPA-TDNN: Qwen3-TTS, Sophon): float32 direct convolutions that carry their
// batch norms (folded into the weights and a bias; a norm before the convolution as a per-input-channel scale / shift /
// ReLU read with the input), zero or reflect padding, the context-aware masking's pooled context, the statistics poolings,
// and the squeeze-excitation and attention-pooling pieces of ECAPA. A thread makes one output position's COB output
// channels, so the input is read once for COB channels and the weights, stored [ci][tap][co], are read as vectors.
// Ported from nextsycl's spk.cpp (the same names, arguments and arithmetic).
#include "ns.h"
#include "ns_internal.hpp"
#include "spk.h"

#include <cmath>

namespace {
constexpr int WGS = 64;

unsigned blocks(int64_t n, int t) { return (unsigned) ((n + t - 1) / t); }

__device__ inline float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ inline float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// a block of WGS (64)'s sum / max; every thread gets it
__device__ float block_sum(float v) {
    __shared__ float part[2];
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) part[wi] = v;
    __syncthreads();
    return part[0] + part[1];
}
__device__ float block_max(float v) {
    __shared__ float part[2];
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) part[wi] = v;
    __syncthreads();
    return fmaxf(part[0], part[1]);
}

// output channels a thread: 16 when that still leaves enough threads, else fewer
int cob_for(int64_t co, int64_t positions, int64_t need = 8192) {
    for (int c : {16, 8}) {
        if (co % c == 0 && (co / c) * positions >= need) return c;
    }
    return 4;
}

// A block of 64 is P = 8 output positions by KS = 8 shares of the input channels (channel c to share c % KS); the
// shares' sums are merged through shared memory by the share 0 threads. The long sums (ci of hundreds) over few
// positions would leave the card's threads idle otherwise.
constexpr int P = 8, KS = 8;

template <int COB>
__global__ void conv1d_k(const float* x, int64_t ci, int64_t l, const float* w, int64_t co, int64_t k, int64_t stride, int64_t dil, int64_t pad,
                         const float* pre, const float* bias, const float* gate, int act, int reflect, float* out, int64_t lo, int64_t n) {
    __shared__ float red[WGS * COB];
    const int li = threadIdx.x, p = li % P, ks = li / P;
    const int64_t id = (int64_t) blockIdx.x * P + p;
    const bool valid = id < n;
    const int64_t t = valid ? id % lo : 0, g = valid ? id / lo : 0;
    float acc[COB];
#pragma unroll
    for (int j = 0; j < COB; ++j) acc[j] = (valid && ks == 0 && bias) ? bias[g * COB + j] : 0.0f;
    if (valid) {
        for (int64_t c = ks; c < ci; c += KS) {
            float ps = 1.0f, ph = 0.0f;
            if (pre) {
                ps = pre[c];
                ph = pre[ci + c];
            }
            for (int64_t kk = 0; kk < k; ++kk) {
                int64_t s = t * stride + kk * dil - pad;
                if (reflect) {
                    // torch's "reflect" (no edge repeat; l > pad)
                    if (s < 0) s = -s;
                    if (s >= l) s = 2 * (l - 1) - s;
                }
                if (s < 0 || s >= l) continue;
                float v = x[c * l + s];
                if (pre) v = fmaxf(v * ps + ph, 0.0f);
                const float* wp = w + (c * k + kk) * co + g * COB;
#pragma unroll
                for (int j = 0; j < COB; j += 4) {
                    const float4 w4 = *reinterpret_cast<const float4*>(wp + j);
                    acc[j] += w4.x * v;
                    acc[j + 1] += w4.y * v;
                    acc[j + 2] += w4.z * v;
                    acc[j + 3] += w4.w * v;
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < COB; ++j) red[li * COB + j] = acc[j];
    __syncthreads();
    if (ks != 0 || !valid) return;
#pragma unroll
    for (int s2 = 1; s2 < KS; ++s2) {
#pragma unroll
        for (int j = 0; j < COB; ++j) acc[j] += red[(s2 * P + p) * COB + j];
    }
#pragma unroll
    for (int j = 0; j < COB; ++j) {
        const int64_t o = (g * COB + j) * lo + t;
        float v = acc[j];
        if (gate) v = gate[o] / (1.0f + expf(-v));
        if (act == 1) v = fmaxf(v, 0.0f);
        if (act == 2) v = tanhf(v);
        if (act == 3) v = tanhf(fmaxf(v, 0.0f));
        out[o] = v;
    }
}

// x [ci, f, t] -> out [co, fo, t]: (kf x kt) taps, padding (kf - 1) / 2 both ways, the stride over the frequency; w [ci][kf][kt][co]
template <int COB>
__global__ void conv2d_k(const float* x, int64_t ci, int64_t f, int64_t t, const float* w, int64_t co, int64_t kf, int64_t kt, int64_t stride,
                         const float* bias, const float* res, int relu, float* out, int64_t fo, int64_t n) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    const int64_t plane = fo * t, pad = (kf - 1) / 2;
    const int64_t tt = id % t, fi = (id / t) % fo, g = id / plane;
    float acc[COB];
#pragma unroll
    for (int j = 0; j < COB; ++j) acc[j] = bias ? bias[g * COB + j] : 0.0f;
    for (int64_t c = 0; c < ci; ++c) {
        for (int64_t a = 0; a < kf; ++a) {
            const int64_t src = fi * stride + a - pad;
            if (src < 0 || src >= f) continue;
            const float* xr = x + (c * f + src) * t;
            for (int64_t b = 0; b < kt; ++b) {
                const int64_t s = tt + b - pad;
                if (s < 0 || s >= t) continue;
                const float v = xr[s];
                const float* wp = w + ((c * kf + a) * kt + b) * co + g * COB;
#pragma unroll
                for (int j = 0; j < COB; j += 4) {
                    const float4 w4 = *reinterpret_cast<const float4*>(wp + j);
                    acc[j] += w4.x * v;
                    acc[j + 1] += w4.y * v;
                    acc[j + 2] += w4.z * v;
                    acc[j + 3] += w4.w * v;
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < COB; ++j) {
        const int64_t o = (g * COB + j) * plane + fi * t + tt;
        float v = acc[j];
        if (res) v += res[o];
        if (relu) v = fmaxf(v, 0.0f);
        out[o] = v;
    }
}

template <int COB>
void conv1d(ns_gpu* g, const float* x, int64_t ci, int64_t l, const float* w, int64_t co, int64_t k, int64_t stride, int64_t dil, int64_t pad,
            const float* pre, const float* bias, const float* gate, int act, int reflect, float* out, int64_t lo) {
    const int64_t n = (co / COB) * lo;
    conv1d_k<COB><<<blocks(n, P), WGS, 0, g->q>>>(x, ci, l, w, co, k, stride, dil, pad, pre, bias, gate, act, reflect, out, lo, n);
}

template <int COB>
void conv2d(ns_gpu* g, const float* x, int64_t ci, int64_t f, int64_t t, const float* w, int64_t co, int64_t kf, int64_t kt, int64_t stride,
            const float* bias, const float* res, int relu, float* out, int64_t fo) {
    const int64_t n = (co / COB) * fo * t;
    conv2d_k<COB><<<blocks(n, WGS), WGS, 0, g->q>>>(x, ci, f, t, w, co, kf, kt, stride, bias, res, relu, out, fo, n);
}

// a channel's context: the mean over time plus the mean of each `seg`-frame segment, repeated over the segment; a block
// of 64 a channel (the sums strided over its threads, merged by block reductions)
__global__ void ctx_k(const float* m, int64_t l, int64_t seg, float* out) {
    const int64_t ch = blockIdx.x;
    const int li = threadIdx.x;
    const float* row = m + ch * l;
    float sum = 0.0f;
    for (int64_t i = li; i < l; i += WGS) sum += row[i];
    const float mean = block_sum(sum) / (float) l;
    for (int64_t a0 = 0; a0 < l; a0 += seg) {
        const int64_t a1 = a0 + seg < l ? a0 + seg : l;
        float s = 0.0f;
        for (int64_t i = a0 + li; i < a1; i += WGS) s += row[i];
        const float v = mean + block_sum(s) / (float) (a1 - a0);
        for (int64_t i = a0 + li; i < a1; i += WGS) out[ch * l + i] = v;
    }
}

// each channel's mean and unbiased standard deviation over time of relu(x * scale + shift)
__global__ void stats_k(const float* x, int64_t c, int64_t l, const float* pre, float* out) {
    const int64_t ch = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= c) return;
    const float s = pre[ch], h = pre[c + ch];
    const float* row = x + ch * l;
    float sum = 0.0f;
    for (int64_t i = 0; i < l; ++i) sum += fmaxf(row[i] * s + h, 0.0f);
    const float mean = sum / (float) l;
    float v = 0.0f;
    for (int64_t i = 0; i < l; ++i) {
        const float d = fmaxf(row[i] * s + h, 0.0f) - mean;
        v += d * d;
    }
    out[ch] = mean;
    out[c + ch] = sqrtf(v / fmaxf((float) l - 1.0f, 1.0f));
}

__global__ void add_k(const float* a, const float* b, int64_t n, float* out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = b ? a[i] + b[i] : a[i];
}

__global__ void se_res_k(const float* h, const float* s, const float* x, int64_t l, int64_t n, float* out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gate = 1.0f / (1.0f + expf(-s[i / l]));
    out[i] = h[i] * gate + x[i];
}

__global__ void tmean_k(const float* x, int64_t l, float* out) {
    const int64_t ch = blockIdx.x;
    const int li = threadIdx.x;
    const float* row = x + ch * l;
    float sum = 0.0f;
    for (int64_t i = li; i < l; i += WGS) sum += row[i];
    const float s = block_sum(sum);
    if (li == 0) out[ch] = s / (float) l;
}

__global__ void softmax_k(float* x, int64_t l) {
    const int64_t ch = blockIdx.x;
    const int li = threadIdx.x;
    float* row = x + ch * l;
    float mx = -3.0e38f;
    for (int64_t i = li; i < l; i += WGS) mx = fmaxf(mx, row[i]);
    mx = block_max(mx);
    float sum = 0.0f;
    for (int64_t i = li; i < l; i += WGS) {
        const float e = expf(row[i] - mx);
        row[i] = e;
        sum += e;
    }
    const float tot = block_sum(sum);
    for (int64_t i = li; i < l; i += WGS) row[i] /= tot;
}

// out[ch] = sum_i w_i x_i, out[c + ch] = sqrt(max(sum_i w_i (x_i - mean)^2, 1e-12)); w_i = a[ch, i], or 1 / l without `a`
__global__ void wstats_k(const float* x, const float* a, int64_t c, int64_t l, float* out) {
    const int64_t ch = blockIdx.x;
    const int li = threadIdx.x;
    const float* row = x + ch * l;
    const float* wr = a ? a + ch * l : nullptr;
    const float uni = 1.0f / (float) l;
    float s = 0.0f;
    for (int64_t i = li; i < l; i += WGS) s += (wr ? wr[i] : uni) * row[i];
    const float mean = block_sum(s);
    float v = 0.0f;
    for (int64_t i = li; i < l; i += WGS) {
        const float d = row[i] - mean;
        v += (wr ? wr[i] : uni) * d * d;
    }
    const float var = block_sum(v);
    if (li == 0) {
        out[ch] = mean;
        out[c + ch] = sqrtf(fmaxf(var, 1e-12f));
    }
}
}  // namespace

extern "C" {

int ns_audio_spk_supported(int64_t co) {
    return co > 0 && co % 4 == 0;
}

int ns_audio_spk_conv1d(ns_gpu* g, const float* x, int64_t ci, int64_t l, const float* w, int64_t co, int64_t k, int64_t stride, int64_t dil, int64_t pad,
                     const float* pre, const float* bias, const float* gate, int act, int reflect, float* out) {
    if (l <= 0 || ci <= 0) return 0;
    if (!ns_audio_spk_supported(co)) return ns_fail("ns_audio_spk_conv1d: output channels a multiple of 4");
    const int64_t lo = (l + 2 * pad - dil * (k - 1) - 1) / stride + 1;
    if (lo <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    switch (cob_for(co, lo, 2048)) {
        case 16: conv1d<16>(g, x, ci, l, w, co, k, stride, dil, pad, pre, bias, gate, act, reflect, out, lo); break;
        case 8: conv1d<8>(g, x, ci, l, w, co, k, stride, dil, pad, pre, bias, gate, act, reflect, out, lo); break;
        default: conv1d<4>(g, x, ci, l, w, co, k, stride, dil, pad, pre, bias, gate, act, reflect, out, lo); break;
    }
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_audio_spk_conv2d(ns_gpu* g, const float* x, int64_t ci, int64_t f, int64_t t, const float* w, int64_t co, int64_t kf, int64_t kt, int64_t stride,
                     const float* bias, const float* res, int relu, float* out) {
    if (t <= 0 || f <= 0 || ci <= 0) return 0;
    if (!ns_audio_spk_supported(co)) return ns_fail("ns_audio_spk_conv2d: output channels a multiple of 4");
    const int64_t pad = (kf - 1) / 2, fo = (f + 2 * pad - kf) / stride + 1;
    NS_CU(cudaSetDevice(g->dev));
    switch (cob_for(co, fo * t)) {
        case 16: conv2d<16>(g, x, ci, f, t, w, co, kf, kt, stride, bias, res, relu, out, fo); break;
        case 8: conv2d<8>(g, x, ci, f, t, w, co, kf, kt, stride, bias, res, relu, out, fo); break;
        default: conv2d<4>(g, x, ci, f, t, w, co, kf, kt, stride, bias, res, relu, out, fo); break;
    }
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_audio_spk_ctx(ns_gpu* g, const float* m, int64_t c, int64_t l, int64_t seg, float* out) {
    if (c <= 0 || l <= 0) return 0;
    if (seg <= 0) return ns_fail("ns_audio_spk_ctx: a segment of 1 or more");
    NS_CU(cudaSetDevice(g->dev));
    ctx_k<<<(unsigned) c, WGS, 0, g->q>>>(m, l, seg, out);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_audio_spk_stats(ns_gpu* g, const float* x, int64_t c, int64_t l, const float* pre, float* out) {
    if (c <= 0 || l <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    stats_k<<<blocks(c, WGS), WGS, 0, g->q>>>(x, c, l, pre, out);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_audio_spk_add(ns_gpu* g, const float* a, const float* b, int64_t n, float* out) {
    if (n <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    add_k<<<blocks(n, WGS), WGS, 0, g->q>>>(a, b, n, out);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_audio_spk_se_res(ns_gpu* g, const float* h, const float* s, const float* x, int64_t c, int64_t l, float* out) {
    if (c <= 0 || l <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    se_res_k<<<blocks(c * l, WGS), WGS, 0, g->q>>>(h, s, x, l, c * l, out);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_audio_spk_tmean(ns_gpu* g, const float* x, int64_t c, int64_t l, float* out) {
    if (c <= 0 || l <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    tmean_k<<<(unsigned) c, WGS, 0, g->q>>>(x, l, out);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_audio_spk_softmax(ns_gpu* g, float* x, int64_t c, int64_t l) {
    if (c <= 0 || l <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    softmax_k<<<(unsigned) c, WGS, 0, g->q>>>(x, l);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_audio_spk_wstats(ns_gpu* g, const float* x, const float* a, int64_t c, int64_t l, float* out) {
    if (c <= 0 || l <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    wstats_k<<<(unsigned) c, WGS, 0, g->q>>>(x, a, c, l, out);
    NS_LAUNCH_CHECK();
    return 0;
}

}  // extern "C"
