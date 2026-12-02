/* nli.h: Nemotron-Labs-Image's own kernels (image/nemotronimage), beside the shared diffusion ones (nsd.h: the float32
 * products on cuBLAS, the RMS norm, SwiGLU, the batched attention) - what its L24SQ decoder needs that they lack: the
 * 2-D rotary positions (each head's halves rotated apart, by the patch's row and by its column) and tanh. Bound by its
 * crate by name (image/nemotronimage/src/ffi.rs). Every buffer is float32; every call is queued on the GPU's stream (the
 * caller syncs) and returns 0, or -1 with the reason in ns_last_error().
 *
 * The arithmetic follows the release's modeling_l24sq_vit.py (NVIDIA, Apache-2.0), written anew here. */
#ifndef NS_IMAGE_NEMOTRONIMAGE_H
#define NS_IMAGE_NEMOTRONIMAGE_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* 2-D rotary positions in place on the queries and keys of a fused projection's rows (x [M rows of `stride`]: q at
 * column 0, k at column H * D; head h at h * D). Each head's D features are two halves, each rotate-halved on its own
 * (L24SQ's _rotate_half_2d): x' = x cos + rot(x) sin with cos, sin [M, D] (the patch's row angles in the first half,
 * its column angles in the second, as build_2d_rope_cache lays them out). */
int ns_image_nli_rope2d(ns_gpu* g, float* x, int64_t M, int64_t H, int64_t D, int64_t stride, const float* cos, const float* sin);

/* x = tanh(x) in place over n values */
int ns_image_nli_tanh(ns_gpu* g, float* x, int64_t n);

#ifdef __cplusplus
}
#endif
#endif
