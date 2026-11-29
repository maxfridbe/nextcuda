/* jv.h: the Jeveration engine's own kernels (kernels/image/jeveration), beside the shared diffusion kernels (nsd.h)
 * and the Qwen3.5 core's. Bound by its crate by name (image/jeveration/src/ffi.rs). Every call is queued on the GPU's
 * queue (the caller syncs) and returns 0, or -1 with the reason in ns_last_error(). */
#ifndef NS_IMAGE_JV_H
#define NS_IMAGE_JV_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* CLIP's QuickGELU in place over n float32 values: x * sigmoid(1.702 x) (OpenAI's CLIP weights were trained with it) */
int ns_image_jv_quick_gelu(ns_gpu* g, float* x, int64_t n);
/* TA-TiTok's pixel end: the patches' linear output lin [G * G, P * P * 3] (row hy * G + wx, column (p1 * P + p2) * 3 + c:
 * einops 'b (p1 p2 c) h w -> b c (h p1) (w p2)') as a picture of G P x G P, then its 3 x 3 convolution (zero padding 1;
 * w [3, 3, 3, 3] as [co, ci, ky, kx], b [3]), then clamp(0, 1) * 255 rounded (half to even): out RGB [G P, G P, 3] bytes */
int ns_image_jv_unpatch_conv(ns_gpu* g, const float* lin, int64_t G, int64_t P, const float* w, const float* b, uint8_t* out);

#ifdef __cplusplus
}
#endif
#endif
