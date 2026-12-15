/* silo.h: the qwen4 engine's silo - kernels tuned for Qwen4-35B-A3B (dist/silo/libnextcuda-qwen4.so, one library for
 * every card, opened by the engine at load for each GPU; without it, or on a card it does not cover, the engine runs on
 * its own kernels in the kind's library, qw4.h).
 *
 * What it covers: a prompt pass's routed NVFP4 experts on Blackwell's block-scaled FP4 tensor cores (compute capability
 * 12.x; the file is built for sm_120a). The pack's experts are read in place (each expert's blob: gate rows, up rows,
 * down rows in NVFP4 blocks of 64 values - four UE4M3 scales, then 32 bytes of E2M1 codes - and a 16-byte FP32 tail
 * {s_gate, s_up, s_down, -}); the activations are rounded to the same format, a UE4M3 scale per 16 values and an FP32
 * scale per row (W4A4). Origin: Basalt's prompt-path FP4 products (jesdga95/basalt, src/prefill/moe_fp4.cu, MIT),
 * themselves after Infernix's grouped NVFP4 GEMM (Apache-2.0); see fp4moe_sm120a.cu. */
#ifndef NS_QW4S_SILO_H
#define NS_QW4S_SILO_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* 1 when this GPU runs the FP4 tensor-core experts (compute capability 12.x and the silo holds sm_120a code), else 0 */
int ns_qw4s_fp4_ok(ns_gpu* g);

/* the scratch ns_qw4s_fp4_moe needs: T tokens of width d, R rows (token, expert pairs) over n experts of width ff */
size_t ns_qw4s_fp4_scratch(int64_t T, int64_t R, int64_t n, int64_t d, int64_t ff);

/* A prompt pass's routed experts, every expert of the layer in two launches (gate/up with the SwiGLU, then down):
 *   blobs [n]     each expert's blob (device address: VRAM, or host memory the GPU reads in place)
 *   bounds [n+1]  rows grouped by expert: expert j's rows are [bounds[j], bounds[j+1]); bounds[n] = R
 *   tok [R]       each row's token (a row of x)
 *   slot [R]      each row's output row in eo
 *   x [T][d]      the layer's MoE input; act [R][ff] the SwiGLU rows (scratch the caller owns); eo [*][d] the rows' outputs
 *   down_off, tail_off: the down matrix and the 16-byte scale tail inside a blob (the gate matrix at 0, up right after it)
 * d and ff multiples of 512; n <= 1024. Every value on the device; the work on the GPU's stream. */
int ns_qw4s_fp4_moe(ns_gpu* g, const uint64_t* blobs, const int32_t* bounds, const int32_t* tok, const int32_t* slot, int64_t n, int64_t R,
                    const float* x, int64_t T, int64_t d, int64_t ff, size_t down_off, size_t tail_off, void* scratch, float* act, float* eo);

/* A decode / verify pass's routed NVFP4 experts on the integer units (every card): the same entries and blobs as the
 * engine's own moe_gate_up / moe_down (qw4.h: ptrs [n_entries] the blobs, beg / cnt each entry's rows in tok / slot),
 * x [T][H] the layer's MoE input, act [*][F] the SwiGLU rows (scratch the caller owns), y [*][H] the rows' outputs;
 * scratch ns_qw4s_dec_scratch(T, H) bytes. H a multiple of 64, F of 64 up to 1024, at most 16 rows an entry. */
size_t ns_qw4s_dec_scratch(int64_t T, int64_t H);
int ns_qw4s_dec_moe(ns_gpu* g, const void* const* ptrs, const int32_t* beg, const int32_t* cnt, const int32_t* tok, const int32_t* slot,
                    int64_t n_entries, const float* x, int64_t T, float* act, float* y, int64_t H, int64_t F, int64_t up_off,
                    int64_t down_off, int64_t scale_off, void* scratch);

/* A prompt pass's gated DeltaNet (Qwen4-35B-A3B: 16 key heads, 32 value heads of 128, 4 conv taps) in chunks of 16 tokens
 * on the tensor cores (every card of the build): qkv [T][2 HK d + HV d] the projection's rows before the convolution,
 * conv [3][channels] the convolution rows before the pass (updated), state [HV][d][d] ([head][value][key], updated),
 * alpha and braw [T][HV] the gate products' rows (gate = softplus(alpha + dt) a, beta = sigmoid(braw)), y [T][HV][d] the
 * outputs (scaled by 1 / sqrt(d), before the output norm); work ns_qw4s_gdn_work(T, HV) bytes. Basalt's (MIT). */
size_t ns_qw4s_gdn_work(int64_t T, int64_t HV);
int ns_qw4s_gdn_prompt(ns_gpu* g, float* state, float* conv, const float* qkv, const float* conv_w, const float* alpha, const float* braw,
                       const float* dt, const float* a, float eps, void* work, float* y, int64_t T, int64_t HK, int64_t HV, int64_t d,
                       int64_t taps);

/* An op of variants alone (the default silo has none, and the engine then reads the rows itself): rows ids [n] of a table
 * of row_bytes-byte rows that starts at byte `base` of the file `path` (UTF-8), into dst [n][row_bytes] - the n-gram
 * table's rows, on the variant's own threads and file handles. 0: read; 1: not read (the engine's reads then). */
int ns_qw4s_rows_read(const char* path, uint64_t base, uint64_t row_bytes, const uint64_t* ids, int64_t n, uint8_t* dst);

/* Ops of variants alone, as ns_qw4s_rows_read: a prompt pass's routed GGUF experts (k-quant / i-quant matrices in each
 * blob: gate [ff][d] at 0, up [ff][d] at up_off, down [d][ff] at down_off), the experts a batch a launch instead of one
 * at a time. addrs [n] the blobs (device addresses) and bounds [n + 1] the experts' rows are host arrays; tok [R] (a
 * row's row of x [T][d]) and slot [R] (its row of eo [*][d]) device arrays. The scratch: ns_qw4s_gguf_moe_scratch bytes
 * for `batch` experts at a time (16-byte aligned; less than a batch of 1: not taken).
 * 0: done on the GPU's stream; 1: not taken (the engine's own path then); -1: an error. */
size_t ns_qw4s_gguf_moe_scratch(int64_t T, int64_t R, int64_t n, int64_t d, int64_t ff, int64_t batch);
int ns_qw4s_gguf_moe(ns_gpu* g, int type_gate, int type_up, int type_down, const uint64_t* addrs, const int32_t* bounds, int64_t n,
                     const int32_t* tok, const int32_t* slot, const float* x, int64_t T, int64_t d, int64_t ff, int64_t up_off, int64_t down_off,
                     void* scratch, size_t scratch_bytes, float* eo);
/* ns_qw4s_fp4_moe with the blobs' addresses on the host as well (blobs_host [n]): Basalt's TMA products (a tensor map an
 * expert, a persistent grid) where the widths fit; NS_QW4_FP4_TMA=0 or no driver entry point: ns_qw4s_fp4_moe */
int ns_qw4s_fp4_moe_host(ns_gpu* g, const uint64_t* blobs, const uint64_t* blobs_host, const int32_t* bounds, const int32_t* tok, const int32_t* slot,
                         int64_t n, int64_t R, const float* x, int64_t T, int64_t d, int64_t ff, size_t down_off, size_t tail_off, void* scratch,
                         float* act, float* eo, const float* wk);
/* wk: the rows' routing weights by slot - the down's rows summed into eo [T][d] (times wk), 1 back if the TMA products do
 * not run (nothing done); null: eo [R][d] by slot */
/* a prompt's MoE after the routing, its end into the streams too: xs [T][G][d] += (sum_k wts [t][k] expert + sigmoid(shg)
 * sh) inj [t][G] (sh null: no shared expert); the combine in the down's epilogue on the TMA products (eo [T][d] then) */
int ns_qw4s_fp4_moe_fin(ns_gpu* g, const uint64_t* blobs, const uint64_t* blobs_host, const int32_t* bounds, const int32_t* tok, const int32_t* slot,
                        int64_t n, int64_t R, const float* x, int64_t T, int64_t d, int64_t ff, size_t down_off, size_t tail_off, void* scratch,
                        float* act, float* eo, const float* wts, int64_t K, float* xs, const float* sh, const float* shg, const float* inj,
                        int64_t G);

/* a prompt's dense products on the int8 tensor cores (i8gemm.cu): rows x [rows][k] (float32, or half) to two int8 terms
 * and a scale a row; a matrix's half expansion [rows][k] to int8 codes and a scale a row; y [m][n] (row stride ldy) =
 * sx sw (W . xh + W . xl / 254), k a multiple of 16; i8_norm_rows: a hyper-connection read's rows - x += o inj first when o
 * is given - group RMS-normed with w, to nrm and to the two int8 terms at once */
int ns_qw4s_i8_norm_rows(ns_gpu* g, float* x, const float* o, const float* inj, const float* w, int64_t rows, int64_t G, int64_t C, float eps,
                         float* nrm, int8_t* hi, int8_t* lo, float* scale);
int ns_qw4s_i8_rows(ns_gpu* g, const void* x, int half, int64_t rows, int64_t k, int8_t* hi, int8_t* lo, float* scale);
int ns_qw4s_i8_weights(ns_gpu* g, const void* wh, int64_t rows, int64_t k, int8_t* w, float* scale);
/* i8_weights_hc: a hyper-connection up matrix [4 C][k]'s int8 rows interleaved by stream (row c 4 + g); i8_gemm_mix: the
 * product with it, mix [m][C] = mean over g of sigmoid(y [m][g C + c]) nrm [m][g C + c] (the up product and the streams' mix
 * in one; xl null: the first term alone) */
int ns_qw4s_i8_weights_hc(ns_gpu* g, const void* wh, int64_t rows, int64_t k, int64_t G, int8_t* w, float* scale);
int ns_qw4s_i8_gemm_mix(ns_gpu* g, const int8_t* xh, const int8_t* xl, const float* sx, const int8_t* w, const float* sw, const float* nrm, float* mix,
                        int64_t m, int64_t C, int64_t k);
int ns_qw4s_i8_gemm(ns_gpu* g, const int8_t* xh, const int8_t* xl, const float* sx, const int8_t* w, const float* sw, float* y, int64_t ldy,
                    int64_t m, int64_t n, int64_t k);

#ifdef __cplusplus
}
#endif
#endif
