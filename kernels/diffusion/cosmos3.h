/* cosmos3.h: what Cosmos3 (NVIDIA's omni world model: its two-pathway transformer and Wan 2.2's video VAE) needs
 * beside the shared diffusion kernels (nsd.h). The model is the foundation's (crates/cosmos3) because three engines run
 * it: the video one (video/cosmos3), the image one (image/cosmos3) and the reasoner (llm side). Linked, like the other
 * diffusion kernels, into every kind's library and bound by name by that crate.
 *
 * Every 16-bit buffer here is bfloat16 (the model's own type; its squared-ReLU activations pass half's range).
 * Volumes are channels-last: [T, H, W, C]. Every call is queued on g's stream (the caller syncs) and returns 0, or -1
 * with ns_last_error(). */
#ifndef NS_COSMOS3_H
#define NS_COSMOS3_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* Attention for head size 128 in one fused kernel, bfloat16 in and out (nsd_flash_attention's scheme with bfloat16
 * tensor-core products): Sq query rows (stride qs elements) over Skv key / value rows (stride kvs), Hq heads over Hkv
 * (head h reads kv head h / (Hq / Hkv)); out [Sq, Hq * 128]. causal: query row i (absolute row row0 + i) sees keys
 * [0, row0 + i] only. Strides multiples of 8. */
int ns_cosmos3_flash(ns_gpu* g, const void* q, int64_t Sq, int64_t qs, const void* k, const void* v, int64_t Skv, int64_t kvs,
                     int64_t Hq, int64_t Hkv, int causal, int64_t row0, void* out);

/* x = relu(x)^2 in place over n bfloat16 values: Nemotron's MLP activation */
int ns_cosmos3_relu2(ns_gpu* g, void* x, int64_t n);

/* rows [row0, row0 + rows) of x [*, C] bfloat16 += bf16(vec) (vec float32 [C]): the timestep's embedding added to
 * the noisy frames' tokens */
int ns_cosmos3_add_vec(ns_gpu* g, void* x, int64_t C, int64_t row0, int64_t rows, const float* vec);

/* Wan's RMS norm over the channels of M voxels: y = x / max(|x|, 1e-12) * sqrt(C) * gamma[c] (rounded to bfloat16 at
 * each step as the reference's bfloat16 arithmetic does), then SiLU when silu != 0. x, out [M, C] bfloat16 (out may be
 * x); gamma float32 [C]. C at most 2,048. */
int ns_cosmos3_rms_ch(ns_gpu* g, const void* x, int64_t M, int64_t C, const float* gamma, int silu, void* out);

/* out [T, H + top + bottom, W + left + right, C] = x [T, H, W, C] with a zero border */
int ns_cosmos3_pad_hw(ns_gpu* g, const void* x, int64_t T, int64_t H, int64_t W, int64_t C, int64_t top, int64_t bottom, int64_t left,
                      int64_t right, void* out);

/* out [N, 2H, 2W, C] = x [N, H, W, C] repeated 2 x 2 (nearest) */
int ns_cosmos3_up2(ns_gpu* g, const void* x, int64_t N, int64_t H, int64_t W, int64_t C, void* out);

/* out [2T, H, W, C] from x [T, H, W, 2C]: frame 2t + i is channels [i C, (i + 1) C) of frame t (Wan's temporal
 * upsample: its time convolution's doubled channels become two frames) */
int ns_cosmos3_time_split(ns_gpu* g, const void* x, int64_t T, int64_t H, int64_t W, int64_t C, void* out);

/* Wan 2.2's AvgDown3D: x [T, H, W, Ci] (T a multiple of ft, H and W of fs) -> out [T/ft, H/fs, W/fs, Co], each output
 * channel the mean of a group of (Ci ft fs fs / Co) of the factor-expanded input channels, as the reference's views
 * order them */
int ns_cosmos3_avg_down(ns_gpu* g, const void* x, int64_t T, int64_t H, int64_t W, int64_t Ci, int64_t ft, int64_t fs, int64_t Co, void* out);

/* Wan 2.2's DupUp3D: x [T, H, W, Ci] -> out [T ft - drop, H fs, W fs, Co], channels repeated and spread over the
 * factors as the reference's views order them; the first `drop` frames left out (the first chunk's ft - 1) */
int ns_cosmos3_dup_up(ns_gpu* g, const void* x, int64_t T, int64_t H, int64_t W, int64_t Ci, int64_t ft, int64_t fs, int64_t Co, int64_t drop,
                      void* out);

/* x [n] bfloat16 += y [n] bfloat16 (rounded once) */
int ns_cosmos3_add(ns_gpu* g, void* x, const void* y, int64_t n);

/* out float32 = x bfloat16 (n values), and back */
int ns_cosmos3_to_f32(ns_gpu* g, const void* x, float* out, int64_t n);
int ns_cosmos3_to_bf16(ns_gpu* g, const float* x, void* out, int64_t n);

#ifdef __cplusplus
}
#endif
#endif
