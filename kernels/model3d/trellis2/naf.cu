// naf.cu (and MoGe-2's convolution helpers: im2col3 with replicate padding, relu, space2, up2): NAF (valeoai/NAF,
// Apache-2.0: "neighborhood attention filtering"), the image-guided feature upsampler Pixal3D conditions its shape and
// texture stages on - this engine's own kernels for it: its picture encoder's 3 x 3 reflect-padded patches (the products
// are nsd's), its group norms (8 groups) with SiLU, the average pools, the axial rotary embedding of its queries, and the
// attention itself, evaluated only where Pixal3D samples the upsampled map. NAF's attention is NATTEN's 2-D neighbourhood
// attention, 9 x 9, dilation = the upsampling factor, on keys and values resized nearest-exact from the low-res grid: a
// query pixel (i, j) attends to the 9 x 9 low-res cells starting at (clamp(i / d - 4, 0, h - 9), clamp(j / d - 4, 0, w -
// 9)) - NATTEN's window, clamped inside the grid. nextsycl's naf.cpp in CUDA, the same names, arguments and arithmetic;
// every loop is bounded by its arguments; each kernel is checked against the reference's NAF
// (`nextcuda model3d check DIR --model pixal3d --stages naf`).
#include "ns.h"
#include "ns_internal.hpp"
#include "t2.h"

#include <cmath>

namespace {

unsigned blocks(int64_t n, int t = 256) { return (unsigned) ((n + t - 1) / t); }
template <typename T> __device__ __forceinline__ T lo(T a, T b) { return a < b ? a : b; }
template <typename T> __device__ __forceinline__ T hi(T a, T b) { return a > b ? a : b; }
__device__ __forceinline__ int64_t lin() { return (int64_t) blockIdx.x * blockDim.x + threadIdx.x; }

__global__ void im2col3_k(const float* x, int64_t H, int64_t W, int64_t C, int64_t row0, int pad, float* out, int64_t n) {
    const int64_t t = lin();
    if (t >= n) return;
    const int64_t K = C * 9, r = t / K, col = t % K;
    const int64_t p = row0 + r, i = p / W, j = p % W;
    const int64_t c = col / 9, ky = (col % 9) / 3, kx = col % 3;
    // reflect padding: -1 -> 1, H -> H - 2; replicate: -1 -> 0, H -> H - 1
    int64_t y = i + ky - 1, xx = j + kx - 1;
    if (pad == 0) {
        y = y < 0 ? -y : (y >= H ? 2 * H - 2 - y : y);
        xx = xx < 0 ? -xx : (xx >= W ? 2 * W - 2 - xx : xx);
    } else {
        y = lo(hi(y, (int64_t) 0), H - 1);
        xx = lo(hi(xx, (int64_t) 0), W - 1);
    }
    out[t] = x[(y * W + xx) * C + c];
}

// the sum over the block (256 threads), every thread given it
__device__ float block_sum(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < (int) (blockDim.x >> 5); ++i) t += red[i];
    __syncthreads();
    return t;
}

__global__ void __launch_bounds__(256) gn_partial_k(const float* x, int64_t N, int64_t C, int64_t cg, int64_t B, int64_t per, float* partial) {
    __shared__ float red[8];
    const int64_t grp = blockIdx.x, gi = grp / B, b = grp % B;
    const int64_t p0 = b * per, p1 = lo(N, p0 + per);
    const int64_t n = (p1 > p0 ? p1 - p0 : 0) * cg;
    float s = 0.f, s2 = 0.f;
    for (int64_t t = threadIdx.x; t < n; t += 256) {
        const float v = x[(p0 + t / cg) * C + gi * cg + t % cg];
        s += v;
        s2 += v * v;
    }
    s = block_sum(s, red);
    s2 = block_sum(s2, red);
    if (threadIdx.x == 0) {
        partial[2 * grp] = s;
        partial[2 * grp + 1] = s2;
    }
}

__global__ void gn_silu_k(const float* x, int64_t C, int64_t cg, const float* mean, const float* rstd, const float* gamma, const float* beta,
                          float* out, int64_t n) {
    const int64_t t = lin();
    if (t >= n) return;
    const int64_t c = t % C, gi = c / cg;
    const float y = (x[t] - mean[gi]) * rstd[gi] * gamma[c] + beta[c];
    out[t] = y / (1.f + expf(-y));
}

__global__ void concat_pool_k(const float* a, int64_t Ca, const float* b, int64_t Cb, int64_t W, int64_t Wo, int64_t f, float* out, int64_t n) {
    const int64_t t = lin();
    if (t >= n) return;
    const int64_t C = Ca + Cb, c = t % C, p = t / C, i = p / Wo, j = p % Wo;
    const float* src = c < Ca ? a : b;
    const int64_t cs = c < Ca ? Ca : Cb, cc = c < Ca ? c : c - Ca;
    float s = 0.f;
    for (int64_t y = 0; y < f; ++y)
        for (int64_t xx = 0; xx < f; ++xx) s += src[((i * f + y) * W + j * f + xx) * cs + cc];
    out[t] = s / (float) (f * f);
}

__global__ void rope_k(float* x, int64_t H, int64_t W, int64_t heads, int64_t D, const float* periods, int64_t total) {
    const int64_t t = lin();
    if (t >= total) return;
    const int64_t half = D / 2, q4 = D / 4;
    const int64_t d = t % half, n = (t / half) % heads, p = t / (half * heads);
    const int64_t i = p / W, j = p % W;
    // the pixel's centre in [-1, 1] per axis (rows, then columns), D / 4 frequencies each: features [0, D/4) turn with
    // the row, [D/4, D/2) with the column, each paired with the feature D / 2 further on
    const float cy = ((float) i + 0.5f) / (float) H * 2.f - 1.f, cx = ((float) j + 0.5f) / (float) W * 2.f - 1.f;
    const float a = 2.f * 3.14159265358979323846f * (d < q4 ? cy : cx) / periods[d % q4];
    const float cs = cosf(a), sn = sinf(a);
    float* r = x + p * heads * D + n * D;
    const float x1 = r[d], x2 = r[d + half];
    r[d] = x1 * cs - x2 * sn;
    r[d + half] = x2 * cs + x1 * sn;
}

constexpr int MH = 8, MK = 9, MU = (MK + 1) * (MK + 1);

__global__ void __launch_bounds__(256) naf_sample_k(const float* q, int64_t O, const float* k, const float* v, int64_t h, int64_t w, int64_t heads,
                                                    int64_t dq, int64_t dv, int64_t ks, float scale, const float* uv, float* out, int64_t stride) {
    __shared__ float wl[4 * MH * MK * MK];
    __shared__ float tl[MH * MU];
    const int64_t dy = O / h, dx = O / w, K2 = ks * ks, U = (ks + 1) * (ks + 1);
    const int64_t p = blockIdx.x;
    const int l = threadIdx.x;
    // the bilinear corners of grid_sample (align_corners=False, border: the coordinate clipped to the map)
    const float fx = fminf(fmaxf(((uv[2 * p] + 1.f) * (float) O - 1.f) * 0.5f, 0.f), (float) (O - 1));
    const float fy = fminf(fmaxf(((uv[2 * p + 1] + 1.f) * (float) O - 1.f) * 0.5f, 0.f), (float) (O - 1));
    const float x0f = floorf(fx), y0f = floorf(fy);
    const int64_t x0 = (int64_t) x0f, y0 = (int64_t) y0f;
    const float lx = fx - x0f, ly = fy - y0f;
    int64_t ci[4], cj[4], ca[4], cb[4];
    float cw[4];
    int64_t amin = h, bmin = w;
    for (int c = 0; c < 4; ++c) {
        ci[c] = y0 + (c >> 1);
        cj[c] = x0 + (c & 1);
        cw[c] = ((c >> 1) ? ly : 1.f - ly) * ((c & 1) ? lx : 1.f - lx);
        if (ci[c] >= O || cj[c] >= O) cw[c] = 0.f;
        ci[c] = lo(ci[c], O - 1);
        cj[c] = lo(cj[c], O - 1);
        // NATTEN's window: centred on the query's low-res cell, shifted to stay inside the grid
        ca[c] = lo(hi(ci[c] / dy - ks / 2, (int64_t) 0), h - ks);
        cb[c] = lo(hi(cj[c] / dx - ks / 2, (int64_t) 0), w - ks);
        if (cw[c] != 0.f) {
            amin = lo(amin, ca[c]);
            bmin = lo(bmin, cb[c]);
        }
    }
    // the logits: corner x head x window cell
    const int64_t tasks = 4 * heads * K2;
    for (int64_t t = l; t < tasks; t += 256) {
        const int64_t c = t / (heads * K2), hh = (t / K2) % heads, s = t % K2;
        float acc = 0.f;
        if (cw[c] != 0.f) {
            const float* qr = q + (ci[c] * O + cj[c]) * heads * dq + hh * dq;
            const float* kr = k + ((ca[c] + s / ks) * w + cb[c] + s % ks) * heads * dq + hh * dq;
            for (int64_t e = 0; e < dq; ++e) acc += qr[e] * kr[e];
        }
        wl[t] = acc * scale;
    }
    __syncthreads();
    // softmax over each window, times the corner's bilinear weight
    if (l < 4 * heads) {
        const int c = l / (int) heads;
        float* r = &wl[l * K2];
        if (cw[c] == 0.f) {
            for (int64_t s = 0; s < K2; ++s) r[s] = 0.f;
        } else {
            float m = r[0];
            for (int64_t s = 1; s < K2; ++s) m = fmaxf(m, r[s]);
            float z = 0.f;
            for (int64_t s = 0; s < K2; ++s) {
                r[s] = expf(r[s] - m);
                z += r[s];
            }
            const float f = cw[c] / z;
            for (int64_t s = 0; s < K2; ++s) r[s] *= f;
        }
    }
    __syncthreads();
    // each head's weight on the cells of the corners' windows together ((ks + 1)^2 from (amin, bmin))
    for (int64_t t = l; t < heads * U; t += 256) {
        const int64_t hh = t / U, u = t % U, a = amin + u / (ks + 1), b = bmin + u % (ks + 1);
        float s = 0.f;
        for (int c = 0; c < 4; ++c) {
            const int64_t ra = a - ca[c], rb = b - cb[c];
            if (ra >= 0 && ra < ks && rb >= 0 && rb < ks) s += wl[(c * heads + hh) * K2 + ra * ks + rb];
        }
        tl[t] = s;
    }
    __syncthreads();
    // the values: each channel the weighted sum of its head's cells
    for (int64_t ch = l; ch < heads * dv; ch += 256) {
        const int64_t hh = ch / dv;
        float acc = 0.f;
        for (int64_t u = 0; u < U; ++u) {
            const float wt = tl[hh * U + u];
            const int64_t a = amin + u / (ks + 1), b = bmin + u % (ks + 1);
            if (wt != 0.f && a < h && b < w) acc += wt * v[(a * w + b) * heads * dv + ch];
        }
        out[p * stride + ch] = acc;
    }
}

__global__ void relu_k(float* x, int64_t n) {
    const int64_t i = lin();
    if (i < n) x[i] = fmaxf(x[i], 0.f);
}

__global__ void space2_k(const float* x, int64_t W, int64_t C, float* out, int64_t n) {
    const int64_t t = lin();
    if (t >= n) return;
    const int64_t c = t % C, p = t / C, X = p % (2 * W), Y = p / (2 * W);
    out[t] = x[(((Y / 2) * W + X / 2) * 4 + (Y % 2) * 2 + X % 2) * C + c];
}

__global__ void up2_k(const float* x, int64_t H, int64_t W, int64_t C, float* out, int64_t n) {
    const int64_t t = lin();
    if (t >= n) return;
    const int64_t c = t % C, p = t / C, X = p % (2 * W), Y = p / (2 * W);
    // bilinear, align_corners=False: the source (d + 0.5) / 2 - 0.5, clipped at 0
    const float sy = fmaxf(((float) Y + 0.5f) * 0.5f - 0.5f, 0.f), sx = fmaxf(((float) X + 0.5f) * 0.5f - 0.5f, 0.f);
    const int64_t y0 = (int64_t) sy, x0 = (int64_t) sx, y1 = lo(y0 + 1, H - 1), x1 = lo(x0 + 1, W - 1);
    const float ly = sy - (float) y0, lx = sx - (float) x0;
    out[t] = (1.f - ly) * ((1.f - lx) * x[(y0 * W + x0) * C + c] + lx * x[(y0 * W + x1) * C + c])
           + ly * ((1.f - lx) * x[(y1 * W + x0) * C + c] + lx * x[(y1 * W + x1) * C + c]);
}

}  // namespace

extern "C" {

int ns_model3d_trellis2_im2col3(ns_gpu* g, const float* x, int64_t H, int64_t W, int64_t C, int64_t row0, int64_t rows, int pad, float* out) {
    if (rows <= 0) return 0;
    if (H < 2 || W < 2 || C <= 0) return ns_fail("ns_model3d_trellis2_im2col3: a map of at least 2 x 2");
    if (pad != 0 && pad != 1) return ns_fail("ns_model3d_trellis2_im2col3: padding 0 (reflect) or 1 (replicate)");
    NS_CU(cudaSetDevice(g->dev));
    const int64_t n = rows * C * 9;
    im2col3_k<<<blocks(n), 256, 0, g->q>>>(x, H, W, C, row0, pad, out, n);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_model3d_trellis2_naf_gn_partial(ns_gpu* g, const float* x, int64_t N, int64_t C, int64_t G, int64_t B, float* partial) {
    if (N <= 0 || G <= 0 || B <= 0 || C % G != 0) return ns_fail("ns_model3d_trellis2_naf_gn_partial: channels a multiple of the groups");
    NS_CU(cudaSetDevice(g->dev));
    gn_partial_k<<<(unsigned) (G * B), 256, 0, g->q>>>(x, N, C, C / G, B, (N + B - 1) / B, partial);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_model3d_trellis2_naf_gn_silu(ns_gpu* g, const float* x, int64_t N, int64_t C, int64_t G, const float* mean, const float* rstd,
                                    const float* gamma, const float* beta, float* out) {
    if (N <= 0) return 0;
    if (G <= 0 || C % G != 0) return ns_fail("ns_model3d_trellis2_naf_gn_silu: channels a multiple of the groups");
    NS_CU(cudaSetDevice(g->dev));
    gn_silu_k<<<blocks(N * C), 256, 0, g->q>>>(x, C, C / G, mean, rstd, gamma, beta, out, N * C);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_model3d_trellis2_naf_concat_pool(ns_gpu* g, const float* a, int64_t Ca, const float* b, int64_t Cb, int64_t H, int64_t W, int64_t f,
                                        float* out) {
    if (f <= 0 || H % f != 0 || W % f != 0) return ns_fail("ns_model3d_trellis2_naf_concat_pool: a factor dividing the map");
    const int64_t n = (H / f) * (W / f) * (Ca + Cb);
    if (n <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    concat_pool_k<<<blocks(n), 256, 0, g->q>>>(a, Ca, b, Cb, W, W / f, f, out, n);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_model3d_trellis2_naf_rope(ns_gpu* g, float* x, int64_t H, int64_t W, int64_t heads, int64_t D, const float* periods) {
    if (D % 4 != 0 || D > 256) return ns_fail("ns_model3d_trellis2_naf_rope: a head of a multiple of 4, at most 256");
    const int64_t n = H * W * heads * (D / 2);
    if (n <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    rope_k<<<blocks(n), 256, 0, g->q>>>(x, H, W, heads, D, periods, n);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_model3d_trellis2_naf_sample(ns_gpu* g, const float* q, int64_t O, const float* k, const float* v, int64_t h, int64_t w, int64_t heads,
                                   int64_t dq, int64_t dv, int64_t ks, float scale, const float* uv, int64_t n, float* out, int64_t stride) {
    if (n <= 0) return 0;
    if (heads > MH || ks > MK || ks % 2 == 0 || h < ks || w < ks || O % h != 0 || O % w != 0)
        return ns_fail("ns_model3d_trellis2_naf_sample: up to 8 heads, an odd window up to 9 inside the grid, a map a multiple of it");
    if (stride < heads * dv) return ns_fail("ns_model3d_trellis2_naf_sample: a stride under the channels");
    NS_CU(cudaSetDevice(g->dev));
    naf_sample_k<<<(unsigned) n, 256, 0, g->q>>>(q, O, k, v, h, w, heads, dq, dv, ks, scale, uv, out, stride);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_model3d_trellis2_relu(ns_gpu* g, float* x, int64_t n) {
    if (n <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    relu_k<<<blocks(n), 256, 0, g->q>>>(x, n);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_model3d_trellis2_space2(ns_gpu* g, const float* x, int64_t H, int64_t W, int64_t C, float* out) {
    const int64_t n = 4 * H * W * C;
    if (n <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    space2_k<<<blocks(n), 256, 0, g->q>>>(x, W, C, out, n);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_model3d_trellis2_up2(ns_gpu* g, const float* x, int64_t H, int64_t W, int64_t C, float* out) {
    const int64_t n = 4 * H * W * C;
    if (n <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    up2_k<<<blocks(n), 256, 0, g->q>>>(x, H, W, C, out, n);
    NS_LAUNCH_CHECK();
    return 0;
}

}  // extern "C"
