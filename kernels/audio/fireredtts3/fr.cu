// fr.cu: the FireRedTTS3 engine's own kernels (fr.h). A flow evaluation is 12 rows and a patch encoder group 5, RedAE's
// sequences a few thousand rows of a 64-row window: plain thread-per-row kernels. Ported from nextsycl's fr.cpp (the
// same names, arguments and arithmetic).
#include "ns.h"
#include "ns_internal.hpp"
#include "fr.h"

#include <cmath>

namespace {

unsigned blocks(int64_t n, int t) { return (unsigned) ((n + t - 1) / t); }

#define FR_ID(n)                                                       \
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; \
    if (id >= (n)) return

__global__ void qk_rope_k(float* x, int64_t xs, int64_t S, int64_t H, int64_t D, const float* w, float eps, const float* inv_freq, int64_t p0,
                          int64_t n) {
    FR_ID(n);
    const int64_t half = D / 2, r = id / H, h = id % H;
    float* p = x + r * xs + h * D;
    if (w) {
        float ss = 0.0f;
        for (int64_t d = 0; d < D; ++d) ss += p[d] * p[d];
        const float inv = rsqrtf(ss / (float) D + eps);
        for (int64_t d = 0; d < D; ++d) p[d] = p[d] * inv * w[d];
    }
    if (inv_freq) {
        const float pos = (float) (p0 + r % S);
        for (int64_t i = 0; i < half; ++i) {
            const float a = pos * inv_freq[i], c = cosf(a), s = sinf(a);
            const float x1 = p[i], x2 = p[i + half];
            p[i] = x1 * c - x2 * s;
            p[i + half] = x2 * c + x1 * s;
        }
    }
}

__global__ void wattn_k(const float* q, const float* k, const float* v, int64_t S, int64_t Hq, int64_t G, int64_t D, int64_t qs, int64_t kvs,
                        int64_t window, float scale, float* out, int64_t n) {
    FR_ID(n);
    const int64_t r = id / Hq, h = id % Hq, b = r / S, i = r % S, kh = h / G;
    const int64_t lo = (window > 0 && i - window + 1 > 0) ? i - window + 1 : 0;
    const float* qi = q + r * qs + h * D;
    float acc[128];
    for (int64_t d = 0; d < D; ++d) acc[d] = 0.0f;
    float mx = -INFINITY, sum = 0.0f;
    for (int64_t j = lo; j <= i; ++j) {
        const float* kj = k + (b * S + j) * kvs + kh * D;
        float s = 0.0f;
        for (int64_t d = 0; d < D; ++d) s += qi[d] * kj[d];
        s *= scale;
        const float nm = fmaxf(mx, s);
        const float corr = expf(mx - nm), p = expf(s - nm);
        sum = sum * corr + p;
        const float* vj = v + (b * S + j) * kvs + kh * D;
        for (int64_t d = 0; d < D; ++d) acc[d] = acc[d] * corr + p * vj[d];
        mx = nm;
    }
    float* o = out + r * (Hq * D) + h * D;
    for (int64_t d = 0; d < D; ++d) o[d] = acc[d] / sum;
}

__global__ void mish_k(float* x, int64_t n) {
    FR_ID(n);
    const float v = x[id];
    x[id] = v > 20.0f ? v : v * tanhf(log1pf(expf(v)));
}

__global__ void rows_k(const float* src, float* dst, int64_t C, int64_t stride, int64_t first, int64_t n) {
    FR_ID(n);
    const int64_t i = id / C, c = id % C;
    dst[id] = src[(first + i * stride) * C + c];
}

__global__ void group_in_k(const float* x, const float* cls, int64_t k, int64_t C, int32_t cls_first, float* out, int64_t n) {
    FR_ID(n);
    const int64_t c = id % C, r = (id / C) % (k + 1), p = id / (C * (k + 1));
    const bool is_cls = cls_first ? r == 0 : r == k;
    const int64_t src = cls_first ? r - 1 : r;
    out[id] = is_cls ? cls[c] : x[(p * k + src) * C + c];
}

__global__ void dit_in_k(const float* xt, const float* bb, const float* spk, int64_t R, int64_t C1, int64_t Cb, int64_t rep, int64_t W, float* out,
                         int64_t n) {
    FR_ID(n);
    const int64_t c = id % W, r = (id / W) % R, b = id / (W * R);
    float v = 0.0f;
    if (c < C1) v = xt[r * C1 + c];
    else if (b == 0) v = c < C1 + Cb ? bb[(r / rep) * Cb + c - C1] : spk[c - C1 - Cb];
    out[id] = v;
}

__global__ void modulate_k(const float* x, int64_t C, const float* scale, const float* shift, float* out, int64_t n) {
    FR_ID(n);
    const int64_t c = id % C;
    out[id] = x[id] * (1.0f + scale[c]) + shift[c];
}

__global__ void euler_k(float* xt, const float* v, int64_t R, int64_t rows, int64_t C, float dt, float cfg, int64_t n) {
    FR_ID(n);
    const int64_t r = R - rows + id / C, c = id % C;
    const float v0 = v[r * C + c], v1 = v[(R + r) * C + c];
    xt[r * C + c] += dt * ((1.0f + cfg) * v0 - cfg * v1);
}

__global__ void spec_k(const float* x, int64_t K, float* reim, int64_t n) {
    FR_ID(n);
    const int64_t t = id / K, k = id % K;
    float mag = expf(x[t * 2 * K + k]);
    mag = fminf(mag, 1e2f);
    const float p = x[t * 2 * K + K + k];
    reim[id * 2] = mag * cosf(p);
    reim[id * 2 + 1] = mag * sinf(p);
}

__global__ void irfft_k(const float* reim, int64_t N, const float* window, float* frames, int64_t n_all) {
    FR_ID(n_all);
    const int64_t K = N / 2 + 1, t = id / N, n = id % N;
    const float* z = reim + t * K * 2;
    float s = z[0] + ((n & 1) ? -1.0f : 1.0f) * z[(K - 1) * 2];
    for (int64_t k = 1; k < K - 1; ++k) {
        const float a = 6.2831853071795864769f * (float) ((k * n) % N) / (float) N;
        s += 2.0f * (z[k * 2] * cosf(a) - z[k * 2 + 1] * sinf(a));
    }
    frames[id] = s / (float) N * window[n];
}

__global__ void ola_k(const float* frames, int64_t T, int64_t N, int64_t hop, int64_t pad, const float* window, float* out, int64_t n_all) {
    FR_ID(n_all);
    const int64_t u = id + pad;
    float y = 0.0f, e = 0.0f;
    for (int64_t t = (u >= N ? (u - N) / hop + 1 : 0); t < T && t * hop <= u; ++t) {
        const int64_t n = u - t * hop;
        if (n >= N) continue;
        y += frames[t * N + n];
        e += window[n] * window[n];
    }
    out[id] = y / e;
}

}  // namespace

#define FR_LAUNCH(kern, n, ...)                                                   \
    do {                                                                          \
        NS_CU(cudaSetDevice(g->dev));                                             \
        kern<<<blocks((n), 256), 256, 0, g->q>>>(__VA_ARGS__);                    \
        NS_LAUNCH_CHECK();                                                        \
    } while (0)

extern "C" {

int ns_audio_fr_qk_rope(ns_gpu* g, float* x, int64_t xs, int64_t rows, int64_t S, int64_t H, int64_t D, const float* w, float eps, const float* inv_freq,
                        int64_t p0) {
    if (rows > 0 && S > 0 && H > 0) FR_LAUNCH(qk_rope_k, rows * H, x, xs, S, H, D, w, eps, inv_freq, p0, rows * H);
    return 0;
}

int ns_audio_fr_wattn(ns_gpu* g, const float* q, const float* k, const float* v, int64_t B, int64_t S, int64_t Hq, int64_t Hkv, int64_t D, int64_t qs,
                      int64_t kvs, int64_t window, float* out) {
    if (B <= 0 || S <= 0) return 0;
    if (D > 128 || Hq % Hkv != 0) return ns_fail("ns_audio_fr_wattn: D <= 128, query heads a multiple of the key heads");
    const int64_t n = B * S * Hq;
    FR_LAUNCH(wattn_k, n, q, k, v, S, Hq, Hq / Hkv, D, qs, kvs, window, 1.0f / sqrtf((float) D), out, n);
    return 0;
}

int ns_audio_fr_mish(ns_gpu* g, float* x, int64_t n) {
    if (n > 0) FR_LAUNCH(mish_k, n, x, n);
    return 0;
}

int ns_audio_fr_rows(ns_gpu* g, const float* src, float* dst, int64_t n, int64_t C, int64_t stride, int64_t first) {
    if (n > 0 && C > 0) FR_LAUNCH(rows_k, n * C, src, dst, C, stride, first, n * C);
    return 0;
}

int ns_audio_fr_group_in(ns_gpu* g, const float* x, const float* cls, int64_t P, int64_t k, int64_t C, int32_t cls_first, float* out) {
    const int64_t n = P * (k + 1) * C;
    if (P > 0 && n > 0) FR_LAUNCH(group_in_k, n, x, cls, k, C, cls_first, out, n);
    return 0;
}

int ns_audio_fr_dit_in(ns_gpu* g, const float* xt, const float* bb, const float* spk, int64_t R, int64_t C1, int64_t Cb, int64_t Cs, int64_t rep, float* out) {
    const int64_t W = C1 + Cb + Cs, n = 2 * R * W;
    if (n > 0) FR_LAUNCH(dit_in_k, n, xt, bb, spk, R, C1, Cb, rep, W, out, n);
    return 0;
}

int ns_audio_fr_modulate(ns_gpu* g, const float* x, int64_t M, int64_t C, const float* scale, const float* shift, float* out) {
    if (M > 0 && C > 0) FR_LAUNCH(modulate_k, M * C, x, C, scale, shift, out, M * C);
    return 0;
}

int ns_audio_fr_euler(ns_gpu* g, float* xt, const float* v, int64_t R, int64_t rows, int64_t C, float dt, float cfg) {
    if (rows > 0 && C > 0) FR_LAUNCH(euler_k, rows * C, xt, v, R, rows, C, dt, cfg, rows * C);
    return 0;
}

int ns_audio_fr_spec(ns_gpu* g, const float* x, int64_t T, int64_t K, float* reim) {
    if (T > 0 && K > 0) FR_LAUNCH(spec_k, T * K, x, K, reim, T * K);
    return 0;
}

int ns_audio_fr_irfft(ns_gpu* g, const float* reim, int64_t T, int64_t N, const float* window, float* frames) {
    if (T > 0 && N > 0) FR_LAUNCH(irfft_k, T * N, reim, N, window, frames, T * N);
    return 0;
}

int ns_audio_fr_ola(ns_gpu* g, const float* frames, int64_t T, int64_t N, int64_t hop, int64_t pad, const float* window, float* out) {
    if (T > 0 && hop > 0) FR_LAUNCH(ola_k, T * hop, frames, T, N, hop, pad, window, out, T * hop);
    return 0;
}

}  // extern "C"
