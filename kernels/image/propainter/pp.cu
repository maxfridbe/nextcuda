/* pp.cu: the ProPainter engine's own kernels (pp.h). Float32, channels-last. Each follows the arithmetic of the
 * PyTorch / torchvision operation it stands for (cited at each), in the same order of operations where the result
 * depends on it, so the engine's stages can be checked against the reference (reference/propainter/ref.py). Written
 * for this engine (no third-party code); the formulas are the libraries' documented ones. */
#include "ns.h"
#include "ns_internal.hpp"
#include "pp.h"

#include <cuda_fp16.h>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <vector>

namespace {

constexpr int TB = 256;

inline unsigned blocks(int64_t n) { return (unsigned) ((n + TB - 1) / TB); }

#define PP_EMPTY(n) do { if ((n) <= 0) return 0; } while (0)

__global__ void k_im2col(const float* x, int64_t H, int64_t W, int64_t ldc, int64_t c0, int64_t C, int64_t kh, int64_t kw, int64_t sh, int64_t sw,
                         int64_t ph, int64_t pw, int64_t dh, int64_t dw, int rep, int64_t Ho, int64_t Wo, int64_t p0, int64_t total, int half, void* out) {
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int64_t K = kh * kw * C;
    int64_t row = i / K, col = i % K;
    int64_t c = col % C, tap = col / C, kx = tap % kw, ky = tap / kw;
    int64_t p = p0 + row;
    int64_t img = p / (Ho * Wo), r = p % (Ho * Wo), oy = r / Wo, ox = r % Wo;
    int64_t y = oy * sh - ph + ky * dh, xx = ox * sw - pw + kx * dw;
    float v = 0.f;
    if (rep) {
        y = y < 0 ? 0 : (y >= H ? H - 1 : y);
        xx = xx < 0 ? 0 : (xx >= W ? W - 1 : xx);
        v = x[((img * H + y) * W + xx) * ldc + c0 + c];
    } else if (y >= 0 && y < H && xx >= 0 && xx < W) {
        v = x[((img * H + y) * W + xx) * ldc + c0 + c];
    }
    if (half) ((__half*) out)[i] = __float2half_rn(v); else ((float*) out)[i] = v;
}

__global__ void k_act(float* x, int64_t n, int64_t C, const float* bias, int act, float a) {
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    if (bias) v += bias[i % C];
    switch (act) {
        case 1: v = v > 0.f ? v : 0.f; break;
        case 2: v = v > 0.f ? v : v * a; break;
        case 3: v = tanhf(v); break;
        case 4: v = 1.f / (1.f + expf(-v)); break;
        default: break;
    }
    x[i] = v;
}

// one block per (image, channel): mean, then the biased variance, both summed in double
__global__ void k_instnorm(float* x, int64_t HW, int64_t C, float eps, int relu) {
    int64_t n = blockIdx.y, c = blockIdx.x;
    float* base = x + n * HW * C + c;
    __shared__ double red[TB];
    double s = 0;
    for (int64_t i = threadIdx.x; i < HW; i += blockDim.x) s += base[i * C];
    red[threadIdx.x] = s;
    __syncthreads();
    for (int k = TB / 2; k > 0; k >>= 1) {
        if ((int) threadIdx.x < k) red[threadIdx.x] += red[threadIdx.x + k];
        __syncthreads();
    }
    double mean = red[0] / (double) HW;
    __syncthreads();
    double v = 0;
    for (int64_t i = threadIdx.x; i < HW; i += blockDim.x) { double d = base[i * C] - mean; v += d * d; }
    red[threadIdx.x] = v;
    __syncthreads();
    for (int k = TB / 2; k > 0; k >>= 1) {
        if ((int) threadIdx.x < k) red[threadIdx.x] += red[threadIdx.x + k];
        __syncthreads();
    }
    float m = (float) mean, inv = (float) (1.0 / sqrt(red[0] / (double) HW + (double) eps));
    for (int64_t i = threadIdx.x; i < HW; i += blockDim.x) {
        float y = (base[i * C] - m) * inv;
        base[i * C] = relu && y < 0.f ? 0.f : y;
    }
}

__global__ void k_copy_ch(float* dst, int64_t ldd, int64_t doff, const float* src, int64_t lds, int64_t soff, int64_t C, int64_t total) {
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int64_t m = i / C, c = i % C;
    dst[m * ldd + doff + c] = src[m * lds + soff + c];
}

__global__ void k_ew(int op, const float* a, const float* b, const float* c, float s, int64_t n, float* out) {
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v;
    switch (op) {
        case 0: v = a[i] + b[i]; break;
        case 1: v = a[i] * b[i]; break;
        case 2: v = a[i] * (1.f - b[i]); break;
        case 3: v = (1.f - c[i]) * a[i] + c[i] * b[i]; break;
        default: v = b ? a[i] * s + b[i] : a[i] * s; break;
    }
    out[i] = v;
}

__global__ void k_mask_mix(const float* a, const float* b, const float* m, int64_t P, int64_t C, int which, float* out) {
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P * C) return;
    float mm = m[i / C];
    out[i] = which ? mm * a[i] + (1.f - mm) * b[i] : (mm > 0.5f ? a[i] : b[i]);
}

__device__ inline float bin01(float v) { return v > 0.1f ? 1.f : 0.f; }

__global__ void k_imgprop(const float* cur, const float* warped, const float* mc, const float* valid, const float* mpv_raw, int64_t P, float* feat,
                          float* mask_out) {
    int64_t p = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= P) return;
    float mpv = bin01(mpv_raw[p]);
    float m = mc[p], v = valid[p];
    float uni = bin01(m * v * (1.f - mpv));
    for (int c = 0; c < 3; c++) feat[p * 3 + c] = uni * warped[p * 3 + c] + (1.f - uni) * cur[p * 3 + c];
    mask_out[p] = bin01(m * (1.f - (v * (1.f - mpv))));
}

// PyTorch's area_pixel_compute_source_index for the linear modes
__device__ inline float src_index(float scale, int64_t dst, int ac) {
    if (ac) return scale * (float) dst;
    float s = scale * ((float) dst + 0.5f) - 0.5f;
    return s < 0.f ? 0.f : s;
}

__global__ void k_resize(const float* x, int64_t H, int64_t W, int64_t C, int64_t Ho, int64_t Wo, int mode, int ac, int64_t total, float* out) {
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int64_t c = i % C, px = (i / C) % Wo, py = (i / C / Wo) % Ho, n = i / C / Wo / Ho;
    const float* xi = x + n * H * W * C;
    if (mode == 1) {
        float sh = (float) H / (float) Ho, sw = (float) W / (float) Wo;
        int64_t y = Ho == H ? py : (Ho == 2 * H ? py >> 1 : (int64_t) floorf((float) py * sh));
        int64_t xx = Wo == W ? px : (Wo == 2 * W ? px >> 1 : (int64_t) floorf((float) px * sw));
        if (y > H - 1) y = H - 1;
        if (xx > W - 1) xx = W - 1;
        out[i] = xi[(y * W + xx) * C + c];
        return;
    }
    float sh = ac ? (Ho > 1 ? (float) (H - 1) / (float) (Ho - 1) : 0.f) : (float) H / (float) Ho;
    float sw = ac ? (Wo > 1 ? (float) (W - 1) / (float) (Wo - 1) : 0.f) : (float) W / (float) Wo;
    float fy = src_index(sh, py, ac), fx = src_index(sw, px, ac);
    int64_t y0 = (int64_t) fy, x0 = (int64_t) fx;
    int64_t y1 = y0 + (y0 < H - 1 ? 1 : 0), x1 = x0 + (x0 < W - 1 ? 1 : 0);
    float ly1 = fy - (float) y0, lx1 = fx - (float) x0, ly0 = 1.f - ly1, lx0 = 1.f - lx1;
    out[i] = ly0 * (lx0 * xi[(y0 * W + x0) * C + c] + lx1 * xi[(y0 * W + x1) * C + c]) +
             ly1 * (lx0 * xi[(y1 * W + x0) * C + c] + lx1 * xi[(y1 * W + x1) * C + c]);
}

// grid_sample (align_corners = True, zeros) at the unnormalized position (ix, iy) of plane x [H, W, C] channel c
__device__ inline float sample_bilinear(const float* x, int64_t H, int64_t W, int64_t C, int64_t c, float ix, float iy) {
    float fx = floorf(ix), fy = floorf(iy);
    int64_t xw = (int64_t) fx, yn = (int64_t) fy, xe = xw + 1, ys = yn + 1;
    float wnw = ((float) xe - ix) * ((float) ys - iy), wne = (ix - (float) xw) * ((float) ys - iy);
    float wsw = ((float) xe - ix) * (iy - (float) yn), wse = (ix - (float) xw) * (iy - (float) yn);
    float v = 0.f;
    auto in = [&](int64_t yy, int64_t xx) { return yy >= 0 && yy < H && xx >= 0 && xx < W; };
    if (in(yn, xw)) v += x[(yn * W + xw) * C + c] * wnw;
    if (in(yn, xe)) v += x[(yn * W + xe) * C + c] * wne;
    if (in(ys, xw)) v += x[(ys * W + xw) * C + c] * wsw;
    if (in(ys, xe)) v += x[(ys * W + xe) * C + c] * wse;
    return v;
}

// flow_warp's grid: the pixel plus the flow, normalized as flow_warp does and back as grid_sample does
__device__ inline void warp_pos(float gx, float gy, float fx, float fy, int64_t H, int64_t W, float* ix, float* iy) {
    float nx = 2.0f * (gx + fx) / (float) (W - 1 > 1 ? W - 1 : 1) - 1.0f;
    float ny = 2.0f * (gy + fy) / (float) (H - 1 > 1 ? H - 1 : 1) - 1.0f;
    *ix = ((nx + 1.f) / 2.f) * (float) (W - 1);
    *iy = ((ny + 1.f) / 2.f) * (float) (H - 1);
}

__global__ void k_warp(const float* x, int64_t H, int64_t W, int64_t C, const float* flow, int nearest, int64_t total, float* out) {
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int64_t c = i % C, p = i / C, px = p % W, py = (p / W) % H, n = p / (H * W);
    const float* xi = x + n * H * W * C;
    float ix, iy;
    warp_pos((float) px, (float) py, flow[p * 2], flow[p * 2 + 1], H, W, &ix, &iy);
    if (nearest) {
        int64_t xx = (int64_t) nearbyintf(ix), yy = (int64_t) nearbyintf(iy);
        out[i] = (xx >= 0 && xx < W && yy >= 0 && yy < H) ? xi[(yy * W + xx) * C + c] : 0.f;
    } else {
        out[i] = sample_bilinear(xi, H, W, C, c, ix, iy);
    }
}

__global__ void k_fbcheck(const float* fw, const float* bw, int64_t H, int64_t W, int64_t total, float* valid) {
    int64_t p = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= total) return;
    int64_t px = p % W, py = (p / W) % H, n = p / (H * W);
    float fx = fw[p * 2], fy = fw[p * 2 + 1];
    float ix, iy;
    warp_pos((float) px, (float) py, fx, fy, H, W, &ix, &iy);
    const float* b = bw + n * H * W * 2;
    float bx = sample_bilinear(b, H, W, 2, 0, ix, iy), by = sample_bilinear(b, H, W, 2, 1, ix, iy);
    float dx = fx + bx, dy = fy + by;
    float mag = (fx * fx + fy * fy) + (bx * bx + by * by);
    float thr = 0.01f * mag + 0.5f;
    valid[p] = (dx * dx + dy * dy) < thr ? 1.f : 0.f;
}

__global__ void k_maxpool(const float* x, int64_t H, int64_t W, int64_t C, int64_t kh, int64_t kw, int64_t sh, int64_t sw, int64_t ph, int64_t pw,
                          int64_t Ho, int64_t Wo, int64_t total, float* out) {
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int64_t c = i % C, ox = (i / C) % Wo, oy = (i / C / Wo) % Ho, n = i / C / Wo / Ho;
    float m = -INFINITY;
    for (int64_t ky = 0; ky < kh; ky++) {
        int64_t y = oy * sh - ph + ky;
        if (y < 0 || y >= H) continue;
        for (int64_t kx = 0; kx < kw; kx++) {
            int64_t xx = ox * sw - pw + kx;
            if (xx < 0 || xx >= W) continue;
            float v = x[((n * H + y) * W + xx) * C + c];
            if (v > m || isnan(v)) m = v;
        }
    }
    out[i] = m;
}

__global__ void k_avgpool2(const float* x, int64_t H, int64_t W, int64_t total, float* out) {
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int64_t Ho = H / 2, Wo = W / 2;
    int64_t ox = i % Wo, oy = (i / Wo) % Ho, r = i / (Wo * Ho);
    const float* p = x + r * H * W + (2 * oy) * W + 2 * ox;
    out[i] = (p[0] + p[1] + p[W] + p[W + 1]) / 4.f;
}

struct Lvls {
    const float* l[4];
    int64_t h[4], w[4];
};

__global__ void k_corr_lookup(Lvls L, int64_t h, int64_t w, const float* coords, int64_t r, float* out) {
    int64_t d = 2 * r + 1, per = d * d, K = 4 * per;
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= h * w * K) return;
    int64_t p = i / K, ch = i % K, lv = ch / per, rem = ch % per;
    int64_t a = rem / d, b = rem % d;   // meshgrid (dy, dx) stacked: the first offset is added to x, the second to y
    float cx = coords[p * 2], cy = coords[p * 2 + 1];
    float scale = (float) (1 << lv);
    float x = cx / scale + (float) (a - r), y = cy / scale + (float) (b - r);
    int64_t H = L.h[lv], W = L.w[lv];
    // bilinear_sampler: normalized, then grid_sample (align_corners = True) back to pixels
    float xg = 2.f * x / (float) (W - 1) - 1.f, yg = 2.f * y / (float) (H - 1) - 1.f;
    float ix = ((xg + 1.f) / 2.f) * (float) (W - 1), iy = ((yg + 1.f) / 2.f) * (float) (H - 1);
    out[i] = sample_bilinear(L.l[lv] + p * H * W, H, W, 1, 0, ix, iy);
}

__global__ void k_convex_up(const float* flow, const float* mask, int64_t h, int64_t w, float* out) {
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= h * w * 64) return;
    int64_t sub = i % 64, p = i / 64, x = p % w, y = p / w;
    int64_t a = sub / 8, b = sub % 8;
    const float* m = mask + p * 576;
    float mx = -INFINITY;
    for (int k = 0; k < 9; k++) mx = fmaxf(mx, m[k * 64 + sub]);
    float e[9], s = 0.f;
    for (int k = 0; k < 9; k++) { e[k] = expf(m[k * 64 + sub] - mx); s += e[k]; }
    float o0 = 0.f, o1 = 0.f;
    for (int k = 0; k < 9; k++) {
        int64_t yy = y + k / 3 - 1, xx = x + k % 3 - 1;
        float f0 = 0.f, f1 = 0.f;
        if (yy >= 0 && yy < h && xx >= 0 && xx < w) { f0 = 8.f * flow[(yy * w + xx) * 2]; f1 = 8.f * flow[(yy * w + xx) * 2 + 1]; }
        float wk = e[k] / s;
        o0 += wk * f0;
        o1 += wk * f1;
    }
    int64_t oy = y * 8 + a, ox = x * 8 + b;
    out[(oy * 8 * w + ox) * 2] = o0;
    out[(oy * 8 * w + ox) * 2 + 1] = o1;
}

__global__ void k_offsets(const float* o, int64_t P, int64_t G, float mag, const float* flow, float* offset, float* mask) {
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    int64_t K = 27 * G, no = 18 * G;
    if (i >= P * K) return;
    int64_t p = i / K, j = i % K;
    float v = o[i];
    if (j < no) {
        float t = mag * tanhf(v);
        if (flow) t += flow[p * 2 + ((j & 1) ? 0 : 1)];   // flow.flip(1): (y, x) at every (dy, dx) pair
        offset[p * no + j] = t;
    } else {
        mask[p * 9 * G + (j - no)] = 1.f / (1.f + expf(-v));
    }
}

// torchvision's bilinear_interpolate (deform_conv2d)
__device__ inline float tv_bilinear(const float* x, int64_t H, int64_t W, int64_t C, int64_t c, float h, float w) {
    if (h <= -1.f || (float) H <= h || w <= -1.f || (float) W <= w) return 0.f;
    int64_t hl = (int64_t) floorf(h), wl = (int64_t) floorf(w), hh = hl + 1, wh = wl + 1;
    float lh = h - (float) hl, lw = w - (float) wl, hh_ = 1.f - lh, hw_ = 1.f - lw;
    float v1 = 0.f, v2 = 0.f, v3 = 0.f, v4 = 0.f;
    if (hl >= 0 && wl >= 0) v1 = x[(hl * W + wl) * C + c];
    if (hl >= 0 && wh <= W - 1) v2 = x[(hl * W + wh) * C + c];
    if (hh <= H - 1 && wl >= 0) v3 = x[(hh * W + wl) * C + c];
    if (hh <= H - 1 && wh <= W - 1) v4 = x[(hh * W + wh) * C + c];
    return hh_ * hw_ * v1 + hh_ * lw * v2 + lh * hw_ * v3 + lh * lw * v4;
}

__global__ void k_deform_cols(const float* x, int64_t H, int64_t W, int64_t C, int64_t G, const float* offset, const float* mask, int64_t p0,
                              int64_t total, int half, void* out) {
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int64_t K = 9 * C;
    int64_t row = i / K, col = i % K, c = col % C, k = col / C;
    int64_t p = p0 + row, ox = p % W, oy = p / W;
    int64_t g = c / (C / G);
    float dy = offset[p * 18 * G + g * 18 + 2 * k], dx = offset[p * 18 * G + g * 18 + 2 * k + 1];
    float m = mask[p * 9 * G + g * 9 + k];
    float y = (float) (oy - 1 + k / 3) + dy, xx = (float) (ox - 1 + k % 3) + dx;
    float v = m * tv_bilinear(x, H, W, C, c, y, xx);
    if (half) ((__half*) out)[i] = __float2half_rn(v); else ((float*) out)[i] = v;
}

__global__ void k_to_float(const __half* x, int64_t n, float* out) {
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(x[i]);
}

// one block per (sequence, head): K into shared memory, the S x S scores, softmax per row, then V in K's place
__global__ void k_win_attn(const float* q, const float* k, const float* v, int64_t S, int64_t D, int64_t ld, float scale, float* out) {
    __shared__ float kv[64 * 128];
    __shared__ float p[64 * 64];
    int64_t b = blockIdx.x, h = blockIdx.y;
    const float* qb = q + b * S * ld + h * D;
    const float* kb = k + b * S * ld + h * D;
    const float* vb = v + b * S * ld + h * D;
    for (int64_t i = threadIdx.x; i < S * D; i += blockDim.x) kv[i] = kb[(i / D) * ld + i % D];
    __syncthreads();
    for (int64_t e = threadIdx.x; e < S * S; e += blockDim.x) {
        int64_t i = e / S, j = e % S;
        const float* qi = qb + i * ld;
        float s = 0.f;
        for (int64_t d = 0; d < D; d++) s += qi[d] * kv[j * D + d];
        p[i * 64 + j] = s * scale;
    }
    __syncthreads();
    if (threadIdx.x < S) {
        float* r = p + threadIdx.x * 64;
        float mx = -INFINITY;
        for (int64_t j = 0; j < S; j++) mx = fmaxf(mx, r[j]);
        float sum = 0.f;
        for (int64_t j = 0; j < S; j++) { r[j] = expf(r[j] - mx); sum += r[j]; }
        for (int64_t j = 0; j < S; j++) r[j] /= sum;
    }
    __syncthreads();
    for (int64_t i = threadIdx.x; i < S * D; i += blockDim.x) kv[i] = vb[(i / D) * ld + i % D];
    __syncthreads();
    float* ob = out + b * S * ld + h * D;
    for (int64_t e = threadIdx.x; e < S * D; e += blockDim.x) {
        int64_t i = e / D, d = e % D;
        float s = 0.f;
        for (int64_t j = 0; j < S; j++) s += p[i * 64 + j] * kv[j * D + d];
        ob[i * ld + d] = s;
    }
}

__global__ void k_to_half(const float* x, int64_t n, __half* out) {
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half_rn(x[i]);
}

__global__ void k_tcols(const float* x, int64_t T, int64_t P, int64_t C, int64_t t, int64_t d, float* out) {
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P * 3 * C) return;
    int64_t p = i / (3 * C), j = i % (3 * C), k = j / C, c = j % C;
    int64_t s = t + (k - 1) * d;
    out[i] = (s >= 0 && s < T) ? x[(s * P + p) * C + c] : 0.f;
}

// the token rows over pixel coordinate y: ty with ty s - p <= y < ty s - p + k
__device__ inline void cover(int64_t y, int64_t k, int64_t s, int64_t p, int64_t n, int64_t* lo, int64_t* hi) {
    int64_t a = y + p - k + 1;
    *lo = a <= 0 ? 0 : (a + s - 1) / s;
    int64_t b = (y + p) / s;
    *hi = b < n - 1 ? b : n - 1;
}

__global__ void k_fold(const float* x, int64_t fh, int64_t fw, int64_t kh, int64_t kw, int64_t s, int64_t p, int64_t H, int64_t W, int64_t C, int64_t total,
                       float* out) {
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int64_t c = i % C, xx = (i / C) % W, y = (i / C / W) % H, n = i / C / W / H;
    int64_t ty0, ty1, tx0, tx1;
    cover(y, kh, s, p, fh, &ty0, &ty1);
    cover(xx, kw, s, p, fw, &tx0, &tx1);
    float v = 0.f;
    for (int64_t ty = ty0; ty <= ty1; ty++)
        for (int64_t tx = tx0; tx <= tx1; tx++) {
            int64_t ky = y + p - ty * s, kx = xx + p - tx * s;
            v += x[((n * fh + ty) * fw + tx) * kh * kw * C + (ky * kw + kx) * C + c];
        }
    out[i] = v;
}

__global__ void k_fold_unfold(const float* x, int64_t fh, int64_t fw, int64_t kh, int64_t kw, int64_t s, int64_t p, int64_t H, int64_t W, int64_t C,
                              int64_t total, float* out) {
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int64_t K = C * kh * kw;
    int64_t j = i % K, tok = i / K, c = j / (kh * kw), ky = (j / kw) % kh, kx = j % kw;
    int64_t tx = tok % fw, ty = (tok / fw) % fh, n = tok / (fw * fh);
    int64_t y = ty * s - p + ky, xx = tx * s - p + kx;
    if (y < 0 || y >= H || xx < 0 || xx >= W) { out[i] = 0.f; return; }
    int64_t ty0, ty1, tx0, tx1;
    cover(y, kh, s, p, fh, &ty0, &ty1);
    cover(xx, kw, s, p, fw, &tx0, &tx1);
    float v = 0.f;
    for (int64_t a = ty0; a <= ty1; a++)
        for (int64_t b = tx0; b <= tx1; b++) {
            int64_t ky2 = y + p - a * s, kx2 = xx + p - b * s;
            v += x[((n * fh + a) * fw + b) * K + c * kh * kw + ky2 * kw + kx2];
        }
    float cnt = (float) ((ty1 - ty0 + 1) * (tx1 - tx0 + 1));
    out[i] = v / cnt;
}

__global__ void k_pad(const float* x, int64_t h, int64_t w, int64_t nh, int64_t nw, int64_t C, int back, int64_t total, float* out) {
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int64_t c = i % C;
    if (back) {
        int64_t xx = (i / C) % w, y = (i / C / w) % h, n = i / C / w / h;
        out[i] = x[((n * nh + y) * nw + xx) * C + c];
    } else {
        int64_t xx = (i / C) % nw, y = (i / C / nw) % nh, n = i / C / nw / nh;
        out[i] = (y < h && xx < w) ? x[((n * h + y) * w + xx) * C + c] : 0.f;
    }
}

__global__ void k_dwpool(const float* x, int64_t nh, int64_t nw, int64_t C, int64_t k, const float* wt, const float* b, int64_t total, float* out) {
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int64_t ph = nh / k, pw = nw / k;
    int64_t c = i % C, px = (i / C) % pw, py = (i / C / pw) % ph, n = i / C / pw / ph;
    float v = 0.f;
    for (int64_t ky = 0; ky < k; ky++)
        for (int64_t kx = 0; kx < k; kx++) v += x[((n * nh + py * k + ky) * nw + px * k + kx) * C + c] * wt[c * k * k + ky * k + kx];
    out[i] = v + (b ? b[c] : 0.f);
}

__global__ void k_windows(const float* x, int64_t T, int64_t nh, int64_t nw, int64_t wh, int64_t ww, int64_t C, int back, int64_t total, float* out) {
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int64_t c = i % C, r = i / C;
    int64_t pos = r % (wh * ww), t = (r / (wh * ww)) % T, win = r / (wh * ww * T);
    int64_t b = nw / ww;
    int64_t wy = win / b, wx = win % b, py = pos / ww, px = pos % ww;
    int64_t src = ((t * nh + wy * wh + py) * nw + wx * ww + px) * C + c;
    if (back) out[src] = x[i]; else out[i] = x[src];
}

__global__ void k_window_keys(const float* x, const float* pool, int64_t T, int64_t nh, int64_t nw, int64_t wh, int64_t ww, int64_t eh, int64_t ew,
                              int64_t P, int64_t C, int64_t win, const int32_t* tsel, int64_t nt, int64_t R, const int* rtab, float* out) {
    int64_t per = wh * ww + R + P;
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nt * per * C) return;
    int64_t c = i % C, r = i / C, j = r % per, ti = r / per;
    int64_t t = tsel[ti];
    int64_t b = nw / ww, wy = win / b, wx = win % b;
    const float* xt = x + t * nh * nw * C;
    if (j < wh * ww) {
        int64_t py = j / ww, px = j % ww;
        out[i] = xt[((wy * wh + py) * nw + wx * ww + px) * C + c];
        return;
    }
    if (j >= wh * ww + R) {
        out[i] = pool[(t * P + (j - wh * ww - R)) * C + c];
        return;
    }
    // the j - wh ww th valid position over the 4 sets in order: (set, row, column) from the table
    int64_t want = j - wh * ww;
    int set = rtab[3 * want], py = rtab[3 * want + 1], px = rtab[3 * want + 2];
    int64_t sy = (set < 2) ? eh : -eh, sx = (set == 0 || set == 2) ? ew : -ew;   // roll by (-sy, -sx): read y + sy
    int64_t y = ((wy * wh + py + sy) % nh + nh) % nh, xx = ((wx * ww + px + sx) % nw + nw) % nw;
    out[i] = xt[(y * nw + xx) * C + c];
}

}  // namespace

#define PP_LAUNCH(n, kern, ...) do { kern<<<blocks(n), TB, 0, g->q>>>(__VA_ARGS__); NS_LAUNCH_CHECK(); } while (0)

extern "C" {

int ns_image_pp_im2col(ns_gpu* g, const float* x, int64_t N, int64_t H, int64_t W, int64_t ldc, int64_t c0, int64_t C, int64_t kh, int64_t kw,
                       int64_t sh, int64_t sw, int64_t ph, int64_t pw, int64_t dh, int64_t dw, int replicate, int64_t Ho, int64_t Wo, int64_t p0,
                       int64_t np, int half, void* out) {
    (void) N;
    int64_t total = np * kh * kw * C;
    PP_EMPTY(total);
    NS_CU(cudaSetDevice(g->dev));
    PP_LAUNCH(total, k_im2col, x, H, W, ldc, c0, C, kh, kw, sh, sw, ph, pw, dh, dw, replicate, Ho, Wo, p0, total, half, out);
    return 0;
}

int ns_image_pp_act(ns_gpu* g, float* x, int64_t n, int64_t C, const float* bias, int act, float a) {
    PP_EMPTY(n);
    NS_CU(cudaSetDevice(g->dev));
    PP_LAUNCH(n, k_act, x, n, C, bias, act, a);
    return 0;
}

int ns_image_pp_instnorm(ns_gpu* g, float* x, int64_t N, int64_t HW, int64_t C, float eps, int relu) {
    if (N <= 0 || HW <= 0 || C <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    k_instnorm<<<dim3((unsigned) C, (unsigned) N), TB, 0, g->q>>>(x, HW, C, eps, relu);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_image_pp_copy_ch(ns_gpu* g, float* dst, int64_t ldd, int64_t doff, const float* src, int64_t lds, int64_t soff, int64_t C, int64_t M) {
    int64_t total = C * M;
    PP_EMPTY(total);
    NS_CU(cudaSetDevice(g->dev));
    PP_LAUNCH(total, k_copy_ch, dst, ldd, doff, src, lds, soff, C, total);
    return 0;
}

int ns_image_pp_ew(ns_gpu* g, int op, const float* a, const float* b, const float* c, float s, int64_t n, float* out) {
    PP_EMPTY(n);
    if (op < 0 || op > 4) return ns_fail("ns_image_pp_ew: no such operation");
    NS_CU(cudaSetDevice(g->dev));
    PP_LAUNCH(n, k_ew, op, a, b, c, s, n, out);
    return 0;
}

int ns_image_pp_mask_mix(ns_gpu* g, const float* a, const float* b, const float* m, int64_t P, int64_t C, int which, float* out) {
    PP_EMPTY(P * C);
    NS_CU(cudaSetDevice(g->dev));
    PP_LAUNCH(P * C, k_mask_mix, a, b, m, P, C, which, out);
    return 0;
}

int ns_image_pp_imgprop(ns_gpu* g, const float* cur, const float* warped, const float* mc, const float* valid, const float* mpv_raw, int64_t P,
                        float* feat, float* mask_out) {
    PP_EMPTY(P);
    NS_CU(cudaSetDevice(g->dev));
    PP_LAUNCH(P, k_imgprop, cur, warped, mc, valid, mpv_raw, P, feat, mask_out);
    return 0;
}

int ns_image_pp_resize(ns_gpu* g, const float* x, int64_t N, int64_t H, int64_t W, int64_t C, int64_t Ho, int64_t Wo, int mode, int ac, float* out) {
    int64_t total = N * Ho * Wo * C;
    PP_EMPTY(total);
    NS_CU(cudaSetDevice(g->dev));
    PP_LAUNCH(total, k_resize, x, H, W, C, Ho, Wo, mode, ac, total, out);
    return 0;
}

int ns_image_pp_warp(ns_gpu* g, const float* x, int64_t N, int64_t H, int64_t W, int64_t C, const float* flow, int nearest, float* out) {
    int64_t total = N * H * W * C;
    PP_EMPTY(total);
    NS_CU(cudaSetDevice(g->dev));
    PP_LAUNCH(total, k_warp, x, H, W, C, flow, nearest, total, out);
    return 0;
}

int ns_image_pp_fbcheck(ns_gpu* g, const float* fw, const float* bw, int64_t N, int64_t H, int64_t W, float* valid) {
    int64_t total = N * H * W;
    PP_EMPTY(total);
    NS_CU(cudaSetDevice(g->dev));
    PP_LAUNCH(total, k_fbcheck, fw, bw, H, W, total, valid);
    return 0;
}

int ns_image_pp_maxpool(ns_gpu* g, const float* x, int64_t N, int64_t H, int64_t W, int64_t C, int64_t kh, int64_t kw, int64_t sh, int64_t sw,
                        int64_t ph, int64_t pw, int64_t Ho, int64_t Wo, float* out) {
    int64_t total = N * Ho * Wo * C;
    PP_EMPTY(total);
    NS_CU(cudaSetDevice(g->dev));
    PP_LAUNCH(total, k_maxpool, x, H, W, C, kh, kw, sh, sw, ph, pw, Ho, Wo, total, out);
    return 0;
}

int ns_image_pp_avgpool2(ns_gpu* g, const float* x, int64_t R, int64_t H, int64_t W, float* out) {
    int64_t total = R * (H / 2) * (W / 2);
    PP_EMPTY(total);
    NS_CU(cudaSetDevice(g->dev));
    PP_LAUNCH(total, k_avgpool2, x, H, W, total, out);
    return 0;
}

int ns_image_pp_corr_lookup(ns_gpu* g, const float* l0, const float* l1, const float* l2, const float* l3, const int64_t* hw, int64_t h, int64_t w,
                            const float* coords, int64_t r, float* out) {
    Lvls L;
    L.l[0] = l0; L.l[1] = l1; L.l[2] = l2; L.l[3] = l3;
    for (int i = 0; i < 4; i++) { L.h[i] = hw[2 * i]; L.w[i] = hw[2 * i + 1]; }
    int64_t total = h * w * 4 * (2 * r + 1) * (2 * r + 1);
    PP_EMPTY(total);
    NS_CU(cudaSetDevice(g->dev));
    PP_LAUNCH(total, k_corr_lookup, L, h, w, coords, r, out);
    return 0;
}

int ns_image_pp_convex_up(ns_gpu* g, const float* flow, const float* mask, int64_t h, int64_t w, float* out) {
    PP_EMPTY(h * w);
    NS_CU(cudaSetDevice(g->dev));
    PP_LAUNCH(h * w * 64, k_convex_up, flow, mask, h, w, out);
    return 0;
}

int ns_image_pp_offsets(ns_gpu* g, const float* o, int64_t P, int64_t G, float mag, const float* flow, float* offset, float* mask) {
    PP_EMPTY(P);
    NS_CU(cudaSetDevice(g->dev));
    PP_LAUNCH(P * 27 * G, k_offsets, o, P, G, mag, flow, offset, mask);
    return 0;
}

int ns_image_pp_deform_cols(ns_gpu* g, const float* x, int64_t H, int64_t W, int64_t C, int64_t G, const float* offset, const float* mask,
                            int64_t p0, int64_t np, int half, void* out) {
    if (C % G) return ns_fail("ns_image_pp_deform_cols: the channels must divide into the groups");
    int64_t total = np * 9 * C;
    PP_EMPTY(total);
    NS_CU(cudaSetDevice(g->dev));
    PP_LAUNCH(total, k_deform_cols, x, H, W, C, G, offset, mask, p0, total, half, out);
    return 0;
}

int ns_image_pp_to_float(ns_gpu* g, const void* x, int64_t n, float* out) {
    PP_EMPTY(n);
    NS_CU(cudaSetDevice(g->dev));
    PP_LAUNCH(n, k_to_float, (const __half*) x, n, out);
    return 0;
}

int ns_image_pp_win_attn(ns_gpu* g, const float* q, const float* k, const float* v, int64_t B, int64_t S, int64_t H, int64_t D, int64_t ld, float* out) {
    if (S > 64 || D > 128) return ns_fail("ns_image_pp_win_attn: sequences of at most 64 rows, heads of at most 128");
    if (B <= 0 || S <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    k_win_attn<<<dim3((unsigned) B, (unsigned) H), 256, 0, g->q>>>(q, k, v, S, D, ld, 1.f / sqrtf((float) D), out);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_image_pp_to_half(ns_gpu* g, const float* x, int64_t n, void* out) {
    PP_EMPTY(n);
    NS_CU(cudaSetDevice(g->dev));
    PP_LAUNCH(n, k_to_half, x, n, (__half*) out);
    return 0;
}

int ns_image_pp_tcols(ns_gpu* g, const float* x, int64_t T, int64_t P, int64_t C, int64_t t, int64_t d, float* out) {
    PP_EMPTY(P * C);
    NS_CU(cudaSetDevice(g->dev));
    PP_LAUNCH(P * 3 * C, k_tcols, x, T, P, C, t, d, out);
    return 0;
}

int ns_image_pp_fold(ns_gpu* g, const float* x, int64_t N, int64_t fh, int64_t fw, int64_t kh, int64_t kw, int64_t s, int64_t p, int64_t H,
                     int64_t W, int64_t C, float* out) {
    int64_t total = N * H * W * C;
    PP_EMPTY(total);
    NS_CU(cudaSetDevice(g->dev));
    PP_LAUNCH(total, k_fold, x, fh, fw, kh, kw, s, p, H, W, C, total, out);
    return 0;
}

int ns_image_pp_fold_unfold(ns_gpu* g, const float* x, int64_t N, int64_t fh, int64_t fw, int64_t kh, int64_t kw, int64_t s, int64_t p, int64_t H,
                            int64_t W, int64_t C, float* out) {
    int64_t total = N * fh * fw * C * kh * kw;
    PP_EMPTY(total);
    NS_CU(cudaSetDevice(g->dev));
    PP_LAUNCH(total, k_fold_unfold, x, fh, fw, kh, kw, s, p, H, W, C, total, out);
    return 0;
}

int ns_image_pp_pad(ns_gpu* g, const float* x, int64_t N, int64_t h, int64_t w, int64_t nh, int64_t nw, int64_t C, int back, float* out) {
    int64_t total = back ? N * h * w * C : N * nh * nw * C;
    PP_EMPTY(total);
    NS_CU(cudaSetDevice(g->dev));
    PP_LAUNCH(total, k_pad, x, h, w, nh, nw, C, back, total, out);
    return 0;
}

int ns_image_pp_dwpool(ns_gpu* g, const float* x, int64_t N, int64_t nh, int64_t nw, int64_t C, int64_t k, const float* w, const float* b,
                       float* out) {
    int64_t total = N * (nh / k) * (nw / k) * C;
    PP_EMPTY(total);
    NS_CU(cudaSetDevice(g->dev));
    PP_LAUNCH(total, k_dwpool, x, nh, nw, C, k, w, b, total, out);
    return 0;
}

int ns_image_pp_windows(ns_gpu* g, const float* x, int64_t T, int64_t nh, int64_t nw, int64_t wh, int64_t ww, int64_t C, int back, float* out) {
    if (nh % wh || nw % ww) return ns_fail("ns_image_pp_windows: the token grid must be whole windows");
    int64_t total = T * nh * nw * C;
    PP_EMPTY(total);
    NS_CU(cudaSetDevice(g->dev));
    PP_LAUNCH(total, k_windows, x, T, nh, nw, wh, ww, C, back, total, out);
    return 0;
}

int ns_image_pp_window_keys(ns_gpu* g, const float* x, const float* pool, int64_t T, int64_t nh, int64_t nw, int64_t wh, int64_t ww, int64_t eh,
                            int64_t ew, int64_t P, int64_t C, int64_t win, const int32_t* tsel, int64_t nt, float* out) {
    (void) T;
    int64_t R = 4 * (wh * ww - (wh - eh) * (ww - ew));
    int64_t total = nt * (wh * ww + R + P) * C;
    PP_EMPTY(total);
    NS_CU(cudaSetDevice(g->dev));
    // the rolled sets' valid positions in order (ProPainter's valid_ind_rolled), made once per shape and card
    static thread_local int* tab = nullptr;
    static thread_local int64_t key[5] = {-1, -1, -1, -1, -1};
    int64_t want[5] = {wh, ww, eh, ew, (int64_t) g->dev};
    if (!tab || memcmp(key, want, sizeof key)) {
        std::vector<int> h;
        for (int set = 0; set < 4; set++)
            for (int64_t q = 0; q < wh * ww; q++) {
                int64_t py = q / ww, px = q % ww;
                bool top = py < wh - eh, bottom = py >= eh, left = px < ww - ew, right = px >= ew;
                bool ok = set == 0 ? !(top && left) : set == 1 ? !(top && right) : set == 2 ? !(bottom && left) : !(bottom && right);
                if (ok) { h.push_back(set); h.push_back((int) py); h.push_back((int) px); }
            }
        if ((int64_t) h.size() != 3 * R) return ns_fail("ns_image_pp_window_keys: the rolled positions do not count up");
        if (tab) cudaFree(tab);
        NS_CU(cudaMalloc(&tab, h.size() * sizeof(int)));
        NS_CU(cudaMemcpy(tab, h.data(), h.size() * sizeof(int), cudaMemcpyHostToDevice));
        memcpy(key, want, sizeof key);
    }
    PP_LAUNCH(total, k_window_keys, x, pool, T, nh, nw, wh, ww, eh, ew, P, C, win, tsel, nt, R, tab, out);
    return 0;
}

}  // extern "C"
