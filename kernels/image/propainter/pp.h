/* pp.h: the ProPainter engine's own kernels (kernels/image/propainter), beside the shared diffusion kernels (nsd.h:
 * the matrix products, layer norm, GELU, attention). Bound by its crate by name (image/propainter/src/ffi.rs).
 *
 * Every tensor is float32 and channels-last: [N, H, W, C], a pixel's C values together (a "row" of a matrix product).
 * A convolution is an unfolding (pp_im2col, pp_deform_cols) into columns [pixels, kh * kw * C] - the taps in (ky, kx, c)
 * order, which is how the engine reorders the weights at load - then one product with the weights. Every call is
 * queued on the GPU's stream (the caller syncs) and returns 0, or -1 with the reason in ns_last_error(). */
#ifndef NS_IMAGE_PP_H
#define NS_IMAGE_PP_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* Columns for a convolution: rows p0 .. p0 + np of the N x Ho x Wo output pixels of x [N, H, W, ldc] (channels c0 ..
 * c0 + C of each pixel), each row the kh x kw taps' C values in (ky, kx, c) order; out [np, kh * kw * C], float32 or
 * (half) IEEE half for a half-precision product. Stride (sh,
 * sw), padding (ph, pw), dilation (dh, dw); `replicate`: a tap outside the frame reads the nearest edge pixel, else 0. */
int ns_image_pp_im2col(ns_gpu* g, const float* x, int64_t N, int64_t H, int64_t W, int64_t ldc, int64_t c0, int64_t C, int64_t kh, int64_t kw,
                       int64_t sh, int64_t sw, int64_t ph, int64_t pw, int64_t dh, int64_t dw, int replicate, int64_t Ho, int64_t Wo, int64_t p0,
                       int64_t np, int half, void* out);

/* In place over n values: act 0 none, 1 relu, 2 leaky relu (slope a), 3 tanh, 4 sigmoid; after adding bias[i % C] when
 * bias is not NULL (C its length) */
int ns_image_pp_act(ns_gpu* g, float* x, int64_t n, int64_t C, const float* bias, int act, float a);

/* Instance norm (no affine; biased variance, eps), in place over x [N, HW, C] per image and channel; relu after when
 * `relu` */
int ns_image_pp_instnorm(ns_gpu* g, float* x, int64_t N, int64_t HW, int64_t C, float eps, int relu);

/* Channel slices: dst[m, doff .. doff + C) (rows ldd apart) = src[m, soff .. soff + C) (rows lds apart), m < M */
int ns_image_pp_copy_ch(ns_gpu* g, float* dst, int64_t ldd, int64_t doff, const float* src, int64_t lds, int64_t soff, int64_t C, int64_t M);

/* Element-wise over n values: op 0 out = a + b; 1 out = a * b; 2 out = a * (1 - b); 3 out = (1 - c) * a + c * b (the
 * GRU's update, z = c); 4 out = a * s (+ b when b is not NULL) */
int ns_image_pp_ew(ns_gpu* g, int op, const float* a, const float* b, const float* c, float s, int64_t n, float* out);

/* One step of ProPainter's image propagation (BidirectionalPropagation, learnable = False), per pixel of P: mpv =
 * the propagated mask warped (bilinear) and made binary (> 0.1), union = bin(mc valid (1 - mpv)); feat [P, 3] = union
 * ? warped : cur; mask_out = bin(mc (1 - valid (1 - mpv))) */
int ns_image_pp_imgprop(ns_gpu* g, const float* cur, const float* warped, const float* mc, const float* valid, const float* mpv_raw, int64_t P,
                        float* feat, float* mask_out);

/* out[p, c] = m[p] ? a[p, c] : b[p, c] with m a value a pixel (> 0.5 true): which = 0; or out = m * a + (1 - m) * b
 * (which = 1, m float) */
int ns_image_pp_mask_mix(ns_gpu* g, const float* a, const float* b, const float* m, int64_t P, int64_t C, int which, float* out);

/* Resize x [N, H, W, C] to [N, Ho, Wo, C]: mode 0 bilinear (align_corners `ac`, PyTorch's source index; scale = in /
 * out), mode 1 nearest (PyTorch's: floor(dst * in / out)) */
int ns_image_pp_resize(ns_gpu* g, const float* x, int64_t N, int64_t H, int64_t W, int64_t C, int64_t Ho, int64_t Wo, int mode, int ac, float* out);

/* flow_warp: out [N, H, W, C] = grid_sample(x, the pixel grid + flow [N, H, W, 2] (x, y), align_corners, zeros
 * padding), `nearest` or bilinear - PyTorch's arithmetic (the grid normalized to [-1, 1] and back) */
int ns_image_pp_warp(ns_gpu* g, const float* x, int64_t N, int64_t H, int64_t W, int64_t C, const float* flow, int nearest, float* out);

/* ProPainter's fbConsistencyCheck: valid [N, H, W] = |fw + warp(bw, fw)|^2 < 0.01 (|fw|^2 + |warp(bw, fw)|^2) + 0.5,
 * the warp bilinear (align_corners, zeros) */
int ns_image_pp_fbcheck(ns_gpu* g, const float* fw, const float* bw, int64_t N, int64_t H, int64_t W, float* valid);

/* Max pooling of x [N, H, W, C] (padding at -inf) to [N, Ho, Wo, C] */
int ns_image_pp_maxpool(ns_gpu* g, const float* x, int64_t N, int64_t H, int64_t W, int64_t C, int64_t kh, int64_t kw, int64_t sh, int64_t sw,
                        int64_t ph, int64_t pw, int64_t Ho, int64_t Wo, float* out);

/* 2 x 2 average pooling (stride 2, the odd edge dropped) of R planes [R, H, W] into [R, H / 2, W / 2] (RAFT's
 * correlation pyramid: a plane per pixel of the first frame) */
int ns_image_pp_avgpool2(ns_gpu* g, const float* x, int64_t R, int64_t H, int64_t W, float* out);

/* RAFT's correlation lookup: for each pixel p of the h x w grid, coords [h w, 2] (x, y), the 4 levels' planes
 * (lvl[i] [h w, hi, wi]), (2r + 1)^2 bilinear samples (align_corners, zeros) at coords / 2^i + (dx, dy): out [h w,
 * 4 (2r + 1)^2], channel i (2r + 1)^2 + (dx + r) (2r + 1) + (dy + r) - RAFT's meshgrid order */
int ns_image_pp_corr_lookup(ns_gpu* g, const float* l0, const float* l1, const float* l2, const float* l3, const int64_t* hw, int64_t h, int64_t w,
                            const float* coords, int64_t r, float* out);

/* RAFT's convex upsampling: flow [h, w, 2] (coords1 - coords0), mask [h, w, 576] (before its softmax) -> out [8h, 8w, 2] */
int ns_image_pp_convex_up(ns_gpu* g, const float* flow, const float* mask, int64_t h, int64_t w, float* out);

/* The deformable alignment's offsets and mask from conv_offset's output o [P, 27 G] (o1, o2, mask thirds): offset
 * [P, 18 G] = mag tanh([o1, o2]) (+ flow (y, x) at every pair when flow [P, 2] is not NULL), mask [P, 9 G] =
 * sigmoid(third) - torchvision's layout (offset pair (dy, dx) for group g and tap k at 2 (g 9 + k)) */
int ns_image_pp_offsets(ns_gpu* g, const float* o, int64_t P, int64_t G, float mag, const float* flow, float* offset, float* mask);

/* torchvision's deform_conv2d columns, 3 x 3, stride 1, padding 1, dilation 1: rows p0 .. p0 + np of the H x W pixels
 * of x [H, W, C], each the 9 taps' C values (ky, kx, c), sampled bilinearly at the tap moved by its group's offset and
 * times its mask (G groups of C / G channels); out float32, or IEEE half (half) */
int ns_image_pp_deform_cols(ns_gpu* g, const float* x, int64_t H, int64_t W, int64_t C, int64_t G, const float* offset, const float* mask,
                            int64_t p0, int64_t np, int half, void* out);

/* out float32 [n] = x half [n] */
int ns_image_pp_to_float(ns_gpu* g, const void* x, int64_t n, float* out);

/* Attention within short sequences: B sequences of S <= 64 rows (sequence b's rows from row b S of q, k, v and out,
 * rows `ld` floats apart), H heads of D <= 128 (head h: columns h D ..); out = softmax(q . k^T / sqrt(D)) . v, float32 -
 * the sparse window attention's windows over their own frame (45 tokens) */
int ns_image_pp_win_attn(ns_gpu* g, const float* q, const float* k, const float* v, int64_t B, int64_t S, int64_t H, int64_t D, int64_t ld, float* out);

/* out half [n] = x float32 [n], rounded to nearest */
int ns_image_pp_to_half(ns_gpu* g, const float* x, int64_t n, void* out);

/* A temporal convolution's columns (kernel 3 along time, dilation d, padding d): for frame t of x [T, P, C], out [P,
 * 3 C] = x[t - d], x[t], x[t + d] (zeros outside) */
int ns_image_pp_tcols(ns_gpu* g, const float* x, int64_t T, int64_t P, int64_t C, int64_t t, int64_t d, float* out);

/* col2im, summing: the patches x [N, fh, fw, kh * kw * C] ((ky, kx, c) order) of a kh x kw, stride s, padding p
 * unfolding folded back into out [N, H, W, C] (each pixel the sum of the patches over it) */
int ns_image_pp_fold(ns_gpu* g, const float* x, int64_t N, int64_t fh, int64_t fw, int64_t kh, int64_t kw, int64_t s, int64_t p, int64_t H,
                     int64_t W, int64_t C, float* out);

/* FusionFeedForward's fold / normalize / unfold: x [N, fh, fw, C * kh * kw] ((c, ky, kx) order, as nn.Fold reads its
 * channels) folded into the H x W frame, each pixel divided by how many patches cover it, unfolded again: out the same
 * shape (a patch's taps outside the frame 0) */
int ns_image_pp_fold_unfold(ns_gpu* g, const float* x, int64_t N, int64_t fh, int64_t fw, int64_t kh, int64_t kw, int64_t s, int64_t p, int64_t H,
                            int64_t W, int64_t C, float* out);

/* Tokens [N, h, w, C] padded with zeros to [N, nh, nw, C] (nh >= h, nw >= w), or cut back (back = 1: x [N, nh, nw, C]
 * -> out [N, h, w, C]) */
int ns_image_pp_pad(ns_gpu* g, const float* x, int64_t N, int64_t h, int64_t w, int64_t nh, int64_t nw, int64_t C, int back, float* out);

/* The sparse window attention's depthwise pooling: out [N, nh / k, nw / k, C] = sum of each k x k block of x [N, nh,
 * nw, C] times w [C, k * k] (+ b [C]) */
int ns_image_pp_dwpool(ns_gpu* g, const float* x, int64_t N, int64_t nh, int64_t nw, int64_t C, int64_t k, const float* w, const float* b,
                       float* out);

/* Window order: x [T, nh, nw, C] (nh = wh * a, nw = ww * b) -> out [a b windows, T, wh ww, C] (back = 0), or back */
int ns_image_pp_windows(ns_gpu* g, const float* x, int64_t T, int64_t nh, int64_t nw, int64_t wh, int64_t ww, int64_t C, int back, float* out);

/* A masked window's keys (or values): the frames tsel[0 .. nt) of x [T, nh, nw, C], each in turn its window's wh ww
 * tokens, the 4 rolled sets' tokens (rolled by (+-eh, +-ew), cyclic; the tokens of the window's own corner region
 * left out, ProPainter's valid_ind_rolled), then the frame's pooled tokens pool [T, P, C]: out [nt (wh ww + R + P), C] */
int ns_image_pp_window_keys(ns_gpu* g, const float* x, const float* pool, int64_t T, int64_t nh, int64_t nw, int64_t wh, int64_t ww, int64_t eh,
                            int64_t ew, int64_t P, int64_t C, int64_t win, const int32_t* tsel, int64_t nt, float* out);

#ifdef __cplusplus
}
#endif
#endif
