/* sfx.h: the MOSS-SoundEffect engine's own kernels (audio/mosssfx), beside the shared diffusion kernels (nsd.h). Bound by
 * its crate by name (audio/mosssfx/src/ffi.rs). 16-bit buffers are bfloat16; every call is queued on the GPU's queue
 * (the caller syncs) and returns 0, or -1 with the reason in ns_last_error(). */
#ifndef NS_AUDIO_SFX_H
#define NS_AUDIO_SFX_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* Wan's modulated layer norm: out[r, c] = LN(x[r])[c] * (1 + scale[c]) + shift[c] for x float32 [M, C], the norm
 * without weights (eps), its statistics in float32 (two passes over the row); scale / shift float32 [C]; out bfloat16. */
int ns_audio_sfx_ln_mod(ns_gpu* g, const float* x, int64_t M, int64_t C, float eps, const float* scale, const float* shift, void* out);

#ifdef __cplusplus
}
#endif
#endif
