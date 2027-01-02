/* rm3.h: the RMBG-3.0 engine's own kernels (kernels/image/rmbg3) - what its VAE (FLUX.2's 32-channel AutoencoderKL, both
 * ways) needs beside the shared diffusion kernels (nsd.h); the transformer runs on the foundation's (zimage.h). Bound by
 * its crate by name (image/rmbg3/src/ffi.rs). 16-bit buffers are IEEE half, pictures channels-last; every call is queued
 * on the GPU's queue (the caller syncs) and returns 0, or -1 with the reason in ns_last_error(). */
#ifndef NS_IMAGE_RM3_H
#define NS_IMAGE_RM3_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* out [P, C] half = group norm of x [P, C] half (G groups over all P pixels, statistics in double), * w + b (float32
 * [C], or NULL): the middle attention's input norm (the resnets' norms are nsd_group_norm_silu) */
int ns_image_rm3_group_norm(ns_gpu* g, const void* x, int64_t P, int64_t C, int64_t G, const float* w, const float* b, float eps, void* out);
/* out [2H, 2W, C] half = nearest 2x of x [H, W, C] half: the up blocks' upsampling before their convolution */
int ns_image_rm3_up2(ns_gpu* g, const void* x, int64_t H, int64_t W, int64_t C, void* out);
/* out [H + 1, W + 1, C] half = x [H, W, C] half with a row and a column of zeros after it: what the encoder's stride-2
 * convolutions read */
int ns_image_rm3_pad_br(ns_gpu* g, const void* x, int64_t H, int64_t W, int64_t C, void* out);

#ifdef __cplusplus
}
#endif
#endif
