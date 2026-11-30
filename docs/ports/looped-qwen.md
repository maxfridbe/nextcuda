# Looped Qwen3.8-27B on nextcuda

sliderforthewin's [Looped-Qwen3.8-27B](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B) is not a new set of
weights: it is the frozen Qwen3.8-27B with its middle layers run more than once a token, and a 62.8M-parameter
"gated workspace" adapter (240 MB of float32, `ckpt_*.safetensors` + `ckpt_*.json`) that makes the extra passes do
something. It runs here as the `qwen35_loop` engine (`llm/qwen35loop`) over the same GGUF the qwen35 card serves
(ISTA-DASLab's GSQ-RCO IQ3_S with its MTP head), card `looped-qwen3.8-27b-gsq-iq3s`.

## What "looped" means here

From the release's reference (`looped_qwen38.py`, MLX; its vLLM plugin's pre-folded `layers.py`), checkpoint v3.1
(`v3.1/ckpt_200`: `core_start 24, core_end 40, gated_workspace, lora_rank 16, lora_alpha 32, coda_lora_layers 12,
T_max 4`):

```text
  prelude  layers 0-23   once
  core     layers 24-39  T times (the card: T = 3 -> 96 layer applications a token), each pass its own KV caches and
                         DeltaNet states
  coda     layers 40-63  once

  pass 0: the frozen layers alone (T = 1 is Qwen3.8 bit for bit)
  pass p = 1 .. T-1, p_idx = p - 1, rem_idx = T - 1 - p (clamped to the trained slots, T_max - 2):
    entry:  x = anchor + tanh(g_state) (rms_match(norm_s(m_prev), anchor) - anchor) + g_mix B_e A_e [norm_s(m_prev), norm_a(anchor)]
    before core layer i:  x = x + dk_i x + gamma_i B_i A_i norm_i(m_prev)          (rank 128, a mixer a step)
    LoRA (rank 16, alpha / rank = 2, its rank gated by 1 + pass_delta[p_idx] + rem_delta[rem_idx]) on the layer's
    q, k, v, o (attention) or in_proj_qkv, in_proj_b, in_proj_a, out_proj (DeltaNet), and up, down
  T > 1: LoopCD-Hidden (arXiv 2610.02185) on the last pass's output, h + 0.15 (h - m_{T-2}) RMS-matched to h; the
  first 12 coda layers with their own LoRAs (no pass gates)
```

anchor is the loop's input (layer 23's output), m_prev the pass before's output; every gate (g_state, g_mix, gamma,
delta_kappa, the LoRA rank gates) is its base plus a per-pass and a per-remaining-passes row, folded at load. The
checkpoint is transformers' layout: a DeltaNet layer's 48 value heads grouped by key head, where llama.cpp's GGUF
tiles them, so in_proj_qkv's v rows, in_proj_b's and in_proj_a's rows and out_proj's columns are reordered at load.

Not taken: the calibrated MTP head (`model-mtp.safetensors`, BF16) - the GGUF's own MTP head drafts (and is verified
exactly as always); the vLLM plugin's thinking-span mask for LoopCD (applied to every row, as the MLX reference does).

## How

- **The core gained a looped depth** (`crates/qwen35`: `Depth`, `load_looped`, `LoopAdapter`, `set_loop`): the layers'
  applications are a list (0-23, 24-39 x T, 40-63), each with its own state in a session; the planner keeps the loop
  and its caches on one GPU (a split never inside it); the adapter is called at the loop's entry, before each looped
  layer, after each projection group (q k v; qkv z beta alpha; o; out; gate up; down) and at the loop's exit. Without a
  depth the applications are the layers and nothing else changes (the qwen35 engine's greedy tokens and top-3
  log-probabilities identical to the deployed build's on the gate prompt).
- **The engine** (`llm/qwen35loop`): the checkpoint folded for T on the GPUs (float32, 269 MiB at T = 3; a LoRA's B
  per pass with its gate and scale in it), the adapter's arithmetic on its own kernels (`kernels/llm/qwen35loop/ql.cu`:
  RMS norms, the low-rank products - float32 sums for up to 8 rows, cuBLAS TF32 for a prompt -, the entry's and mixer's
  ends, LoopCD).
- **Its silo** (`kernels/llm/qwen35loop/silo/qls.cu`, `dist/silo/libnextcuda-qwen35loop.so`): decode and verify rows
  (at most 8) of a projection group's LoRAs in two launches (their ranks, then all their outputs), a mixer in two (the
  norm folded into its rank sums, the element-wise end into its outputs), started from `ns_ql_mm` / `ns_ql_mix`.
- **Picking the engine**: the file says `qwen35`; `NS_LLM_ARCH=qwen35_loop` (the card's env) makes
  `nextcuda_llm::kind_for` take this engine for it.

## Checks

- T = 1 against the qwen35 engine: the same logits bit for bit (teacher-forced 53 tokens, the same split).
- Against an offline float32 reference (`ref.py`: transformers' Qwen3.5 forward written over the GGUF's dequantized
  weights in numpy, the adapter from `looped_qwen38.py`, the LoRAs applied in transformers' grouped order) on a
  71-token sequence, the engine's teacher-forced rows (53 positions):

| | KL(ref, engine) mean / max | top-1 the same | largest logit difference |
|---|---|---|---|
| T = 1: the qwen35 engine (and this one at T = 1) against the reference at T = 1 | 0.00039 / 0.0074 | 100% | - |
| **T = 3: this engine against the reference at T = 3** | **0.00032 / 0.0048** (TF32 prompt products; 0.00016 / 0.0022 with the earlier float32 ones) | 100% | 2.4 |
| T = 1 (the qwen35 engine) against the reference at T = 3 | 0.0047 / 0.056 | 100% | 14.1 |

  The looped engine is as close to the looped reference as the plain engine is to the plain one (the products'
  Q8_1 activations and the q8_0 cache), and 15x closer than the unlooped model is: the passes, the adapter and its
  layout are what the reference computes. (The reference: `ref.py` run over 71 tokens, ~30 min on the box's CPU from a
  float16 cache of the dequantized layers; not kept in the tree - Python is not a runtime here.)

- Verify rows against one-row passes (`llm spec-check`, MTP drafts on, the silo): 0 difference, top-1 the same in all
  46 rows. Greedy decode with the silo and without it (`NS_SILO=0`): the same 96 tokens.

## Speed and memory (brainiac-nvidia: RTX 5070 + RTX 3060, q8_0 cache, no vision tower)

`nextcuda llm generate`, greedy, 32K session, MTP drafts on (2 a step) unless said; the qwen35 card's engine on the same
file and settings beside it:

| | Looped (T = 3) | Qwen3.8 (qwen35) |
|---|---|---|
| prompt 202 tokens / 4,666 / 25,841 | 298 / 943 / **958 tok/s** | 521 / 1,462 / 1,494 tok/s |
| 256 tokens written after 202 (MTP; accepted) | **39.7 tok/s** (146 of 196) | 66.4 (157 of 183) |
| the same without drafts | 22.5 tok/s | 35.4 |
| 128 written after 25.8K (MTP) | 35.5 tok/s | 51.1 |
| VRAM, 5070 / 3060 (nvidia-smi peak) | 11,073 / 4,601 MiB (layers 23-63 / 0-22) | 11,045 / 3,399 MiB (16-63 / 0-15) |

A token is 96 layer applications against 64, so 0.67x is the loop's own price: decode without drafts is at 0.63x
(the adapter ~5%), prompts at 0.64x (the 5070 runs 73 of the 96 applications). Before the silo's fused LoRAs and
mixers decode was 22.3 tok/s without drafts (the plain kernels; same tokens); prompts were 680 tok/s at 25.8K before
the prompt rows' low-rank products went to cuBLAS TF32 (nsys: the float32 tile kernel had been 23% of the GPU time).
At 64K the planner moves the whole loop to the 3060 (425 tok/s prompts, 26 tok/s decode): the card stays at 32K.
