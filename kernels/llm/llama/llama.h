/* llama.h: the llama engine's own kernels (dense LLaMA-style decoders as llama.cpp's `llama` architecture stores them:
 * Janus-Pro-7B's language model, DeepSeek-LLM 7B), its C ABI, bound by its crate by name (llm/llama/src/ffi.rs). What
 * the shared kernels do not have: the rotary positions on adjacent pairs (llama.cpp's NORM rope - its converter
 * permutes the query and key rows so that pairs (2i, 2i+1) turn together), without a norm before them. The rest (the
 * products from the stored blocks, RMS norm, SwiGLU, the half cache and the attention) is the nemotronh and qwen35
 * engines'. Float32, row-major, queued on the GPU's stream; 0, or -1 with the reason in ns_last_error. */
#ifndef NS_LLAMA_H
#define NS_LLAMA_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* In place, per row t and head h of q [T][Hq x D] (qs floats apart) and k [T][Hk x D] (ks apart; k may be null): the
 * first n_rot features of the head turned in adjacent pairs (2i, 2i+1) by the angle (p0 + t) * theta^(-2i / n_rot) */
int ns_llama_rope(ns_gpu* g, float* q, int64_t qs, int64_t Hq, float* k, int64_t ks, int64_t Hk, int64_t T, int64_t D, int64_t n_rot, float theta,
                  int64_t p0);

/* Floats of scratch ns_llama_attn_decode needs for T rows of Hq heads at positions p0.. */
int64_t ns_llama_attn_scratch(int64_t T, int64_t Hq, int64_t p0);
/* Causal attention for few rows (decode, short verify passes; heads of 128, scale 1/sqrt(128)): rows q [T][Hq x 128]
 * (qs floats apart) at positions p0.., row t over keys [0, p0 + t] of the half cache [Hkv][cap][128]: out [T][Hq x 128].
 * The keys split in runs of 256 over blocks (a warp a key, a lane four features, the softmax online), merged after */
int ns_llama_attn_decode(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t cap,
                         int64_t p0, float* out, float* scratch);

#ifdef __cplusplus
}
#endif
#endif
