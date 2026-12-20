/* silo.h: MiniMax H3's silo (dist/silo/libnextcuda-h3.so): the denoiser block's costly kernels tuned for that model
 * alone. One library for every card; bound by name by crates/h3/src/silo.rs, for the engines that run H3's denoiser
 * (video/h3, image/ph3image).
 *
 * The denoiser's stream is bfloat16 (NSD_BF16 = 2), the text encoder's and the video decoder's half (NSD_F16 = 1). Every
 * call queues on `stream` of card `dev` (the nsd context's: nsd_stream) and does not wait. 0: queued; 1: not a shape or a
 * type this silo takes - nothing was queued, the caller runs the shared kernel; -1: failed, the reason in
 * ns_last_error() of the kind's library. */
#ifndef NS_VIDEO_H3_SILO_H
#define NS_VIDEO_H3_SILO_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* n values of Q4_K (qtype 12) or Q6_K (14) blocks, n a multiple of 256, as `dt` (half or bfloat16): nsd_dequant's numbers */
int ns_video_h3_silo_expand(int dev, void* stream, const void* src, int qtype, int64_t n, void* out, int dt);

/* The two sides of an int8 ConvRot product (nsd_int8_linear's contract, the product between them nsd_int8_mma's):
 * rotate_quant: x [rows, K] in dt, every `group` (256) values times the normalized regular Hadamard matrix in float32, the
 * row divided by its largest / 127 (scale [rows]) and rounded to int8, q [rows, K]; K a multiple of 256 up to 14,336.
 * scale_out: out [rows, N] in dt = acc * xs[row] * ws[column]; N a multiple of 8 */
int ns_video_h3_silo_rotate_quant(int dev, void* stream, const void* x, int dt, int64_t rows, int64_t K, int group, int8_t* q, float* scale);
int ns_video_h3_silo_scale_out(int dev, void* stream, const int32_t* acc, int64_t rows, int64_t N, const float* xs, const float* ws, void* out, int dt);

/* Attention in one fused kernel, softmax(q k^T / sqrt(D)) v: B sequences of S rows each, H heads of D = 64 or 128,
 * row strides `stride` (multiples of 8), all in dt; out [B * S, H * D] in dt (nsd_attention_batch's contract) */
int ns_video_h3_silo_attention(int dev, void* stream, const void* q, const void* k, const void* v, int dt, int64_t B, int64_t S, int64_t H,
                               int64_t D, int64_t stride, void* out);

/* The same for Sq queries over the S keys and values of another sequence (MPEG-Diffusion's region rows; the DWD head's
 * global rows): row strides `qstride` and `stride`; out [Sq, H * D] (nsd_attention_qk's contract) */
int ns_video_h3_silo_attention_over(int dev, void* stream, const void* q, int64_t Sq, int64_t qstride, const void* k, const void* v, int64_t S, int64_t stride,
                                    int dt, int64_t H, int64_t D, void* out);

#ifdef __cplusplus
}
#endif
#endif
