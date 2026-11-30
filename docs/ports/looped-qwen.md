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

The rest of the release, ported after (each in the engine; the core only gained the hooks named below):

- **LoopCD on the thinking rows** (`NS_QL_LOOPCD_SPAN=think`, the default). The release means LoopCD for `<think>`
  generation ("thinking-only; 0.0 when thinking=False", docs/V31_AND_LOOPCD_REVIEW.md); its vLLM plugin, given the
  thinking token ids, masks the rows with `compute_thinking_token_mask(..., include_end_token=False)` - the `<think>`
  row in, the rows after it in, the `</think>` row out. The engine applies that mask (`adapter::think_mask`, the same
  three rules; LoopCD launched on each run of masked rows) but carries the span state across passes in each session
  (in checkpoints, copies and rollbacks too), so decode rows inside a span get it - the plugin is stateless and gives a
  tagless decode slice `continuation_thinking=False`, which would leave the thinking itself without LoopCD. `all`: every
  row (the MLX reference's default). Checks: a prompt with no tags gives exactly the omega-0 logits; a span from the
  first row gives exactly every-row LoopCD's logits up to the `</think>` row and differs from it after; a span opened
  later gives exactly omega 0's up to its `<think>` row; spec-check in a thinking answer: 0 difference (default plan).
- **The calibrated MTP head** (`NS_QL_MTP=model-mtp.safetensors`): the release's BF16 head, written once beside it as a
  Q8_0 GGUF of `blk.64.*` (`mtp.rs`; 451 MB), sharing the model's embedding and head, reading the last layer's rows
  before the output norm (`mtp_hidden_state_mode = "pre_norm"`). Its q / k norms and final norm are stored
  zero-centred and the release's runtimes use them as stored (neither its +1 heuristics fires on this file), so they are
  taken so - adding 1 drops acceptance (141 of 202 against 150 of 190). Measured against the GGUF's own head (T = 3, 32K,
  greedy, 256 tokens, two runs each, the same tokens out):

  | drafts a step | prompt | GGUF head: accepted, tok/s | calibrated: accepted, tok/s |
  |---|---|---|---|
  | 2 | hash-map explanation | 151 of 187, 42.7 | 150 of 190, 42.0 |
  | 2 | ISO-date parser (code) | 149 of 192, 41.3 | 148 of 197, 40.4 |
  | 2 | "is 391 prime" | 164 of 179, 47.6 | 164 of 178, 48.5 |
  | 2 | 4.7K-token document, 128 written | 79 of 89, 44.7 | 75 of 96, 41.1 |
  | 3 | hash map / code | 154 of 228, 36.4 / 157 of 223, 38.6 | 155 of 234, 37.2 / 151 of 226, 36.1 |
  | 4 | hash map / code | 173 of 234, 28.7 / 164 of 238, 25.9 | 169 of 240, 27.2 / 157 of 242, 24.5 |

  No better here (its 3.57 drafts a round were measured on the release's own runtime and its bf16 / 8-bit base, not on
  this IQ3_S file), so the card keeps the GGUF's head; the calibrated one is an option.
- **Pictures**: the release's vLLM plugin registers `LoopedQwen3_5ForConditionalGeneration` (Qwen3-VL's vision tower in
  front of the looped language model), so pictures go through the loop like any row. The card loads the mmproj beside
  the model (on the 3060; the plan unchanged: layers 23-63 still on the 5070 at 32K). A drawn red circle and blue square:
  "There are two shapes on a white background: a red circle on the left side, a blue square on the right side."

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
- **What the core holds of it** (`crates/qwen35`, shared by qwen35, MOSS-Image, Haru, Jeveration): only the generic
  parts - the looped depth (`Depth`: the applications list, each pass's states, the plan keeping the loop on one GPU),
  the hook points (`LoopAdapter`: entry, mix, exit, projection groups; `Cx` carries the pass's tokens and position) and a
  draft block from another file (`MtpFrom`: no embedding or head of its own, read before the output norm). Everything
  about this model - its adapter's arithmetic, LoRA layouts, LoopCD's spans, the MTP conversion - is in `llm/qwen35loop`
  and its kernels / silo. Without a depth, an adapter or `MtpFrom`, the qwen35 engine's output is unchanged (its gate
  prompt's text and top-3 log-probabilities identical to the deployed build's).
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

- Verify rows against one-row passes (`llm spec-check`, MTP drafts on, the silo): 0 difference at the card's split
  (NS_SPLIT=23: layers 0-22 on the 3060), four prompts x 94 rows, and at 18. Until the shared decode products' fix
  (kernels/llm/nemotronh: each float step rounded on its own) the 3060's one- and two-column products disagreed in the
  last bits for some rows - plain Qwen3.8 too (two of four prompts up to 9e-3 relative at that split) - and the drift
  carried on through the states; round 1's build had it (9.1e-3). The gate runs `llm/qwen35#spec` and
  `llm/qwen35loop#spec` now hold it. Greedy decode with the silo and without it (`NS_SILO=0`): the same 96 tokens.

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
