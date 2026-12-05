# Qwen4-35B-A3B on nextcuda

Qwen's first Qwen4 (Qwen/Qwen4-35B-A3B, 2026-12, Apache-2.0): transformers' `qwen4_moe`, the Qwen4-Exp architecture
(llama.cpp and Basalt call it `qwen4exp`). nextcuda runs kaushikvira's Basalt pack of RadixArk's NVFP4 checkpoint
(`kaushikvira/Qwen4-35B-A3B-nvfp4-basalt`, one 45 GB `.basalt` file) as the `llm/qwen4` engine, card
`qwen4-35b-a3b-nvfp4`, on the RTX 5070 of brainiac-nvidia with host memory - the RTX 3060 stays free.

## The model

From `modeling_qwen4_moe.py` (transformers 5.27.0.dev0), what is new to nextcuda:

- **Hyper-connections.** The residual is four streams of 2,048. Before each mixer and each MoE a gated read mixes them
  into one input: a grouped RMS norm, a rank-256 gate (`silu(down(x) / 4)`, then `sigmoid(up(...))`), the mean over the
  streams. The block's output is added back to each stream with its own weight, `2 sigmoid(inject(x) / 4)`. The head
  reads a last mix of the four.
- **QSA, Qwen's sparse attention** (one layer in four: 16 query / 2 KV heads of 256, rotary on 64, a sigmoid output
  gate). An indexer (4 heads of 128) keeps a compressed key for every complete group of 4 tokens (mean, RMS norm, rotary
  at the group's first position). Each query scores the groups with `sum over heads of relu(q . k) / sqrt(128)`, keeps
  the best 512 (2,048 tokens) plus its own unfinished group, and attends to those alone. Up to 2,051 tokens of context
  every group is kept, so the attention is plain causal; the engine takes the dense attention there and the indexer's
  path past it.
- **The n-gram embedding (PLE)** on the second layer. The token's bigram and trigram are hashed (splitmix64 multipliers,
  XOR, modulo a prime per head) into 16 heads of a 160M-row table (21.8 GB as Q8_0). The row is gated by each stream
  (`sigmoid(sqrt|k.q| sign)`) and runs through a dilated causal convolution (4 taps, 3 apart). An end-of-text blocks the
  tokens before it.
- Gated DeltaNet (32 value / 16 key heads of 128, a **sigmoid** output gate) is Qwen3.5's; 256 experts of 512 (softmax
  top-8, renormalized) and a shared expert behind a sigmoid gate.

## What was written, from where

| part | here | from |
|---|---|---|
| the `.basalt` v2 container read as a GGUF (`meta.gguf_kv` its metadata and tokenizer, `meta.tensors` its tensors, a tensor of expert blobs a layer) | `crates/gguf/src/basalt.rs` | Basalt's `model_format.hpp`, `tools/convert/model_sections.py` |
| the forward pass, sessions, checkpoints, the expert store and its cache | `llm/qwen4/src/lib.rs` | transformers' modeling code |
| the n-gram hashing (`_shift_right_ignore_eos`, the heads' ids) and the table's rows | `llm/qwen4/src/ple.rs` | transformers |
| hyper-connections, the router, the NVFP4 experts through address tables, PLE gate and convolution, the DeltaNet's sigmoid gate, the indexer (compression, scores, selection, sparse attention), decode products (F32 / BF16 / Q8_0 / Q6_K with float32 rows) | `kernels/llm/qwen4/qw4.cu` | new |
| DeltaNet (conv, L2 norm, gates, scan), rotary q/k norm, the half cache and its attention, SwiGLU, the half expansions and cuBLAS | qwen35's, nemotronh's and inkling2's kernels, called by name | as they are |
| Qwen4's chat format, the `qwen4` pre-tokenizer (llama.cpp's QWEN35 pattern) | `crates/tok` (`qwen4_chat`) | Qwen's `chat_template.jinja` / `encoding_qwen4.py` |
| the reference | `reference/qwen4/hf_ref.py` | transformers' own model, fed the pack's dequantized weights |

How the pack stores the model (Basalt's converter, `tools/convert/checkpoint.py`): llama.cpp's tensor names. Dense
projections are Q6_K, the head and token rows Q8_0, the hyper-connection and router matrices BF16, and the RMS norm
weights are stored + 1. The DeltaNet's value heads are in llama.cpp's order (GGUF head j is the checkpoint's
(j % 16) x 2 + j / 16, which makes qwen35's tiled q/k expansion right). A is stored as -exp(A_log). An expert is one
blob: gate rows, up rows and down rows in ggml's NVFP4 blocks (64 values: four UE4M3 scales, then 32 bytes of E2M1
codes), then FP32 {s_gate, s_up, s_down, 0}. RadixArk's calibrated codes and scales are unchanged.

## Memory on one 12 GB card

The experts are 16.9 GiB, so they cannot all sit on the 5070. Layout, by what the card reports (`free_or_guess`):

- **VRAM (11.2 GiB measured serving):** dense weights and head 2.33 GiB, the arena 0.4 GiB, the session's state
  (63 MiB of DeltaNet states + 26 KiB a token of KV and indexer keys), a 64-expert staging area for prompt passes, and
  experts in every other byte, less a reserve (`NS_QW4_RESERVE_MIB`, 600). That is about 4,700 of the 10,240 experts
  (7.8 GiB) at 4K of context, about 4,200 at the card's 32K.
- **Host memory (19.1 GB resident serving):** every expert's copy in page-locked memory (16.9 GiB) and the token rows
  (0.5 GiB). An expert that is not in a VRAM slot is read in place by the expert kernels over PCIe. Each warp copies its
  rows to shared memory in 16-byte loads; scattered 4-byte loads of mapped memory ran at ~11 GB/s, staged ones at ~15.
- **The n-gram table stays in the file** (21.8 GB); a pass reads its 16 rows a token (parallel `pread`s for a prompt;
  the page cache keeps the frequent ones).
- **The VRAM slots follow decode.** Every 4 decode passes the routing counts are read back, scores decay (0.9), and up
  to 32 host experts routed more than 1.5x the coldest resident ones are copied in. The load fills the slots from the
  expert profile: the server's own (`NS_EXPERT_PROFILE`, which it writes when it stops), else `expert-profile.qw4`
  beside the model, else the pack's `qwen4exp-40x256.prof`. Basalt calls that file a natural-order cold-start
  heuristic; it put 54% of the routed experts in host memory.

Share of routed experts read from host memory, and decode speed (the 256-token story, 4K session, 4,739 experts in
VRAM):

| slots | host share | decode |
|---|---|---|
| fixed by the pack's profile (`NS_QW4_ADAPT=0`) | 53.9% | 20.6 tok/s |
| following decode, from the pack's profile | 17.3% (falling through the run) | 42.5 tok/s |
| every expert in host memory (`NS_QW4_EXPERTS_VRAM=0`) | 100% | 22.4 tok/s |

A mixed 2,090-token run (code, maths, three languages, JSON, prose) ended at 21.4% host reads and 42.5 tok/s. Its
profile is `expert-profile.qw4` on brainiac.

**Host reads: copied or computed on the CPU?** On the 5070's PCIe 4.0 x16 link the GPU reading host experts in place
(~15 GB/s) is what runs; DMA copies into VRAM are what the slot cache and the prompt staging use. A CPU path for the
cold experts was not built for this card (see "Not done"). The 3060 sits on a PCIe x1 link (nvidia-smi: current width
1x), so a 3060 layout must compute its cold experts on the CPU. A 3060 + 5070 split would hold every expert in the two
cards' VRAM (16.9 GiB of experts + 2.3 GiB dense < 23 GiB), but it was not wanted here: the 3060 serves other models.

## Checks

Against transformers' own model (`reference/qwen4/hf_ref.py`: `Qwen4MoeForCausalLM` in float32 on the CPU, its dense
weights the pack's dequantized, the converter's transforms undone, the experts and n-gram rows read from the pack when
asked for), teacher-forced, logits row by row (`nextcuda llm generate --ids P --score-ids S --dump` /
`--ref`). The difference left is the engine's arithmetic.

| text | rows | KL mean | KL median | top-1 same | perplexity (reference) |
|---|---|---|---|---|---|
| a 34-token chat prompt, then the engine's own 96 greedy tokens | 96 | 0.0079 | 1.2e-5 | 99% | 1.0647 (1.0700) |
| 2,900 tokens of docs, then 64 (QSA's indexer active) | 64 | 0.0089 | 0.0050 | 61% (61%) | 4.271 (4.223) |
| the same, `NS_QW4_EXACT=1` (no product rounds its activations) | 64 | 0.0048 | 0.0017 | 61% | 4.237 (4.223) |
| 1,900 tokens, then 64 (dense attention), int8 prompt products | 64 | 0.0082 | 0.0010 | 83% (81%) | 1.887 (1.918) |

Greedy: the reference's argmax equals the engine's greedy token at 94 of the 96 positions (the two others are
near-ties).

What this found: the first prompt path ran the dense products on qwen35's int8 tiles, which round the activations to
8 bits. That cost KL 0.020 at short context and +6% perplexity at 2,900 tokens (4.485 against 4.223). The prompt
products are now half GEMMs (the matrix expanded to half, cuBLAS on the tensor cores, float32 sums; the int8 tiles
stay as `NS_QW4_PROMPT_INT8=1`). The decode products read float32 rows (Q6_K included: `ns_qw4_mv` decodes ggml's
`dequantize_row_q6_K` layout). With nothing rounded (`NS_QW4_EXACT`) the indexer's sparse path is within 0.3% of the
reference's perplexity. What is left at long context is the half KV cache and the attention's half products.

Through the front door (`nextcuda rpc llm.chat`, reasoning effort low): "What is the capital of Australia, and why
was it chosen over Sydney and Melbourne?" gives Canberra, the 1908 compromise between Sydney and Melbourne, its
thinking in `reasoning_content`; 44 prompt tokens, 149 generated at 41.2 tok/s.

## Speed (brainiac-nvidia, RTX 5070, PCIe 4.0 x16)

`nextcuda llm generate`, greedy:

| run | prompt | decode |
|---|---|---|
| a 38-token prompt, 256 tokens | 61 tok/s | 42.5 tok/s |
| a 285-token prompt, 1,805 tokens | 256 tok/s | 42.5 tok/s |
| a 2,900-token prompt, 128 tokens | 480 tok/s | 40.3 tok/s |
| through the front door, 44 / 149 tokens | | 41.2 tok/s |

Where a decode token's time goes (`NS_QW4_TIME=1`, GPU synced between parts, a cold start's 256 tokens): experts 43%
(the host reads), hyper-connection reads 16%, DeltaNet 14%, the shared expert 8%, the head 5%, QSA 4%. The
hyper-connections' gate matrices are short and wide (256 x 8,192, 4 x 8,192), and a warp a row gave the GPU too few
warps. A block a row for such matrices (`ns_qw4_mv`) took their reads from 9.1 to 4.4 ms a token and the head from
4.3 to 1.4 ms. Decode went 33.9 -> 42.5 tok/s.

The prompt path is bound by the experts. Its CUDA-core FP32 products decode NVFP4 for every group of 16 rows: 61% of
a 2,900-token prompt's time, ~16 ms a layer for 512 rows (~0.8 TFLOP/s). Staging the host experts by DMA added 11%
(431 -> 480 tok/s). A tensor-core grouped GEMM (the 5070's native FP4) is the next step there.

## Not done

- **The 3060 / 3080 layout** of unsloth's GGUF (UD-IQ4_XS: the same `qwen4exp` with llama.cpp's merged
  `attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`, IQ4_XS / Q4_K experts and an IQ4_NL engram part of 11.5 GB).
  It is in progress on this branch: the 3060's x1 link wants the cold experts on the CPU.
- A tensor-core prompt path for the NVFP4 experts; CUDA graphs for decode (~1,300 launches a token).
- The MTP drafter (`mtp/*` sections: a QSA layer with Q2_0 experts), the DFlash 2 drafter, the vision tower
  (`vision/mmproj`).
- Contexts beyond the card's 32K: the indexer path is checked to 3K tokens. Its selection is a search per row over
  all complete groups (fine at 32K: 8,192 groups); KV is half (26 KiB a token).
- Rollback of part of a pass (only verify passes need it, and nothing drafts).
