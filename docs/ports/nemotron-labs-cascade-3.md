# Nemotron-Labs Cascade-3 on nextcuda

NVIDIA's Nemotron-Labs Cascade-3-30B-A3B (2026-12, OpenMDW-1.1) is Nemotron 3 Nano's hybrid 30B-A3B post-trained with
Cascade RL and multi-domain on-policy distillation for agentic coding and tool use. Its architecture is unchanged
(`NemotronHForCausalLM`, llama.cpp's `nemotron_h_moe`), so nextcuda runs it on the engine it already had for that family,
`llm/nemotronh` (Nemotron 3.5 Super; Nemotron-Labs-Image's language model), with what that engine lacked added. Two
builds, two cards:

- **`nemotron-labs-cascade-3-q4ks`**: prithivMLmods' Q4_K_S GGUF (20.4 GiB) over the RTX 3060 and the RTX 5070 of
  brainiac-nvidia, every weight resident, 64K context.
- **`nemotron-labs-cascade-3-nvfp4`**: Xylolabs' ModelOpt NVFP4 checkpoint, converted on the box, over the same two
  cards (17.6 GiB); **`nemotron-labs-cascade-3-nvfp4-5070`** the same file on the RTX 5070 alone with the experts that do
  not fit in pinned host memory.

## The model

From the release's `config.json` and llama.cpp's `src/models/nemotron-h.cpp` (6afa9a3): 52 pre-norm residual blocks of
width 2,688 in the pattern `MEMEM*EMEMEM*...` - 23 Mamba-2 mixers (64 heads of 64, 8 groups, state 128, conv 4), 23 MoE
layers (a sigmoid router with a selection bias picks 6 of 128 experts, the weights renormalized and scaled by 2.5; each
expert relu^2(up) then down at 1,856, on the full width - no latent; a relu^2 shared expert of 3,712) and 6 attention
layers (32 query heads over 2 key heads of 128, no positions). Vocabulary 131,072 (Mistral's tekken), untied head,
context 1M. Nothing here is new to the engine: Nemotron-Labs-Image added the plain (non-latent) MoE in 9ffa3d7.

The chat template is Nemotron 3 Nano's line, not 3.5's: every assistant turn's thinking kept (`<think>R</think>text`),
tool results in a `tool` turn, `<|im_start|>assistant\n<think>` to generate (`<think></think>` with thinking off), no
effort line. `nemotron_chat` takes that form (`nemotron_cascade_chat`) once the process has read a GGUF with this template
(`Tokenizer::from_gguf`); a test holds it to the template rendered by jinja2.

## The files

**prithivMLmods' GGUFs.** The hidden width, 2,688, is not a whole number of 256-value blocks, so llama-quantize falls back
from the K-quants for almost every tensor: the Q4_K_S file is Q5_0 (ups, the Mamba and attention inputs, the embedding)
and Q5_1 (some downs) with Q4_K only for `ssm_out` and `attn_output`, 20.4 GiB; Q4_K_M is Q5_0 + Q8_0 (22.8 GiB), Q2_K and
Q4_0 are Q4_0 (16.7 GiB). Q4_K_S is the largest that fits the two 12 GB cards whole with a context. The converter also
records every tensor with four dimensions (`[2688, 10304, 1, 1]`); `nextcuda-gguf` now drops a tensor's trailing unit
dimensions past the second, so it reads as a two-dimensional one.

**Xylolabs' NVFP4** (`Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4` 302439f, `hf_quant_config.json`: ModelOpt 0.48,
`quant_algo NVFP4`, group 16): the 5,888 routed experts' matrices are E2M1 codes (`weight` U8, two a byte) with an FP8 E4M3
scale a 16 values (`weight_scale`) and a float32 scale a matrix (`weight_scale_2`, ~5e-5), plus a calibrated
`input_scale` for 4-bit activations; everything else (embedding, Mamba, attention, router, shared experts, head) stays
bfloat16. `tooling/nemotron-labs-cascade-3/convert-nvfp4.sh` runs llama.cpp's converter (6afa9a3): the experts repacked as
ggml's `block_nvfp4` (64 values: four UE4M3 scales, 32 bytes of codes) with `ffn_{up,down}_exps.scale` beside them, and the
bfloat16 tensors written as Q8_0 (`--outtype q8_0`: 2.2 GiB, not 4.4 - room for experts on a 12 GB card). The
`input_scale`s are not read: activations are 8-bit here (W4A8). By Xylolabs' card the experts in NVFP4 with 16-bit
activations sit at mean KL 0.048 from bfloat16, 0.121 with 4-bit activations.

## What was added, where

| part | here |
|---|---|
| a model's layers split over several cards: each part loads its layers (the first the embedding, the last the head), its session state on its card, the rows handed on through host memory; the split from what each card reports free (two cards: the most layers on the last of `--gpu` with both whole; `NS_SPLIT` pins it); a split part plans its session and pass buffers from the model's widths | `llm/nemotronh/src/{lib,engine}.rs` (`load_split`, `part_need`, `split`) |
| a prompt of several passes pipelined over the cards: the first card's thread reads pass k + 1 while another runs the next card on pass k (`NS_NH_PIPELINE=0`: one after the other; the same logits, checked) | `feed_pipe` |
| attention of any length: the shared kernel keeps a row's scores in shared memory (12,288 keys at most); the silo's is flash attention in float32 - a block a (row, key head, split) with the key head's 16 query heads together, keys and values in tiles of 32 through shared memory, the softmax online, the splits merged | `kernels/llm/nemotronh/silo/attn.cu` (the engine's first silo) |
| NVFP4 in the block reader: E2M1 codes through MXFP4's table (twice their values) to int8, each 16's UE4M3 scale (ggml's `ue4m3_to_fp32`, with its 0.5) as the half's scale - so the decode products, the expansions to half for the prompt GEMMs and the embedding take it as every other type; only `nh_iq.cu` dispatches it (`NSQ_TYPES_NH`) | `kernels/llm/nemotronh/nh_blocks.cuh` |
| the experts' per-matrix scales: up's applied to the up rows before relu^2 (unscaled, relu^2 reaches ~1e9: past half and Q8_1's half scale - the first try, folding s_up^2 into the combine, gave NaN), down's in the combine's weight | `Moe::up_scale`, `fold` |
| Cascade-3's chat form | `crates/tok` (`nemotron_cascade_chat`) |
| the reference: llama.cpp's logits for a prompt and a scored text, and its greedy tokens | `reference/cascade3/c3-ref.cpp` |

No third-party kernel code; the flash attention and the NVFP4 reader are this port's own.

## Two cards

The 3060 sits on a PCIe x1 link on this box, so nothing of the GGUF build is streamed: the plan puts layers 0..27 on the
3060 (11.3 GiB with a 64K session and passes of 1,024 rows) and 28..51 with the head on the 5070 (10.6 GiB). A token
crosses once (10.5 KB through pinned memory). Pass buffers measured 147 MiB at 512 rows against the 187 the plan sets
aside. At 128K the 3060 still fits when both cards are otherwise empty (0.1 GiB left), so the card asks for 64K; when no
split fits both whole, the first card takes what fits and the last its experts through its cache (its link is the fast
one) - with another process on the 5070 that was 6-25 tok/s.

## Checks

Reference: llama.cpp 6afa9a3 built with CUDA (`c3-ref`, both cards, ubatch 512), on the same file; the prompt the gate's
(53 tokens, the chat template, effort low), then 805 tokens of `docs/architecture.md` teacher-forced (`llm generate
--score-ids --ref`): KL of each next-token distribution, top-1 agreement, perplexity.

| build | where | KL mean (max) | top-1 same | perplexity (llama.cpp) | greedy, same before the first difference |
|---|---|---|---|---|---|
| Q4_K_S | 3060 + 5070 | 0.0258 (0.58) | 91.6% | 22.49 (22.35) | 43 of 96 |
| Q4_K_S | the 3060 alone (experts in host memory) | 0.0257 (0.59) | 91.6% | 22.47 | |
| NVFP4 | the 5070 alone (experts in host memory) | 0.0252 (0.59) | 91.6% | 21.78 (21.76) | 52 of 96 |

What that KL is worth: llama.cpp against itself, the same file with ubatch 1 instead of 512 (its decode kernels instead
of its prompt ones), is KL 0.060, top-1 87.5%, perplexity 22.25 - this model moves more than most with rounding (Mamba
states carried over 805 tokens), and nextcuda is closer to llama.cpp's prompt path than llama.cpp's own decode path is.
The engine's paths agree with each other: decode-width scoring passes (`NS_SCORE_STEP=4`) 0.0240, the quantized products
instead of the half GEMMs (`NS_NH_DENSE_GEMM_MIN` past the rows) 0.0202, the silo's attention against the shared kernel
0.0258 / 0.0254. The pipelined prompt gives the same tokens and the same top-3 log-probabilities as one card after the
other (4.8K and 18.9K prompts). Between the two quants (llama.cpp's own logits): KL 0.136, top-1 82.4%; NVFP4's
perplexity on this text is the lower (21.76 against 22.35).

Through the OpenAI API (`llm serve` on the Q4_K_S file, both cards, 64K): the thinking comes back as `reasoning_content`
and the answer as `content`; `reasoning_effort: none` closes the thinking in the prompt; a `tools` request answers with a
`tool_calls` entry (`get_weather {"city": "Paris"}`, `finish_reason: tool_calls`) and the `tool` turn with its result is
read and answered from; streaming as the other chat models.

## Speed (brainiac-nvidia)

`llm generate`, greedy, 256 tokens written after the gate's prompt (53 tokens), or 128 after a 22,624-token prompt of
`docs/` text; llama.cpp 6afa9a3 built with CUDA for sm_86 and sm_120: `llama-bench -fa 1 -p 0 -n 256` (tg; `-d 22624`
for the long one). Both programs the 3060 first and the 5070 last with the head (`--gpu 1,0`; llama.cpp `-dev
CUDA1/CUDA0` - its default order, the 5070 first, writes 134 with the Q4_K_S file and 114 with the NVFP4 one).

| written (tok/s) | short | after 22.6K |
|---|---|---|
| nextcuda Q4_K_S, both cards | **154** | 139 |
| llama.cpp Q4_K_S, both cards | 150 | 141 |
| nextcuda NVFP4, both cards (`nemotron-labs-cascade-3-nvfp4`) | **133** | **124** |
| llama.cpp NVFP4, both cards | 125 | 119 |
| nextcuda NVFP4, the 5070 alone (experts in pinned memory) | 36 | |
| llama.cpp NVFP4, the 5070, experts on the CPU (`-ncmoe 99`) | 36 (± 13) | |

Read: 22,624 tokens in 33 s (690 tok/s) with Q4_K_S, 26.5 s (850) with NVFP4, as before; llama.cpp's prompt speed stays
2.5-4x ahead (below).

### Decode: what closed the gap (2026-12-21)

The port wrote 118 (Q4_K_S) and fell to 94 by 22K. nsys on the decode (`--cuda-graph-trace=node`; llama.cpp's the same
way) put it down to the time between kernels, not the products - every product ran at 80-95% of its card's bandwidth,
the same as llama.cpp's to the microsecond on each shape:

| | 3060 span | 5070 span | between tokens |
|---|---|---|---|
| the port | 4.89 ms (busy 4.60) | 3.17 ms (busy 2.77) | 0.25 ms |
| llama.cpp | 3.92 ms (busy 3.89) | 2.68 ms | 0.41 ms |
| now | 4.05 ms (busy 3.99) | 2.55 ms (busy 2.51) | 0.11 ms |

- **The routing on the GPU** (`ns_nh_route`, decode with a layer's experts in VRAM): the router's logits were read back at
  every MoE layer (23 waits a token) to choose and upload the experts' addresses; a block a token now picks the six
  (sigmoid plus the bias, the lower index on a tie as the host's sort), writes the addresses, rows and weights, and the
  products read them. 117 -> 123.
- **The rows to the next card ordered on the GPUs** (`copy_from_peer_async`): the host no longer waits for the 3060 before
  queueing the 5070's work.
- **The decode scan a warp a row** (`ssm_warp_k`: the 128 state values four a lane, the dot with C by shuffles): 28.8 ->
  12 us a layer on the 3060; **the MoE combine over columns too** (one block a token was 13 us on the 3060). 123 -> 130.
- **The decode layers as CUDA graphs** (`ns_capture_launch_keep`: captured each token, the kept graph updated): ~350
  kernels a token on the 3060 back to back. One graph of the card's layers kept the 3060 idle while the host captured it
  (0.9 ms); a graph of four layers, the first of one, lets it start at once. 130 -> 145.
- **Fewer, quicker small kernels**: the residual add and the next layer's norm in one kernel, at 1,024 threads for
  decode rows (the norm alone was 6.4 us on the 3060 at 256; `ns_nh_rms_norm` keeps 256 - other engines share it), a
  plain MoE's experts reading the layer input's Q8_1 (it was quantized twice), relu^2 inside the quantize before each
  down product. 145 -> 150.
- **The greedy pick on the GPU** (`Sampler::greedy`: the argmax there, 4 bytes back instead of 512 KB of logits and the
  host's argmax): 150 -> 154.
- **Attention for decode rows** (the silo's `attn_dec_k`): the prompt kernel took 470 us a call at 22K keys on the 3060
  (3% of its arithmetic: 32-key tiles, four barriers each). A thread a key now scores it against the 16 query heads (the
  row read once, the queries four at a time from shared memory, two keys a thread), a warp a head keeps the softmax, a
  thread a dim sums the values for all 16 heads; splits of 256 keys, merged in parallel. 138 us a call; after 22K, 94 ->
  139 (NVFP4 107 -> 124).

Each has its switch (`NS_NH_DEV_ROUTE`, `NS_NH_PEER_HAND`, `NS_NH_SSM_WARP`, `NS_NH_GRAPH`, `NS_NH_GRAPH_LAYERS`,
`NS_NH_ADD_RMS`, `NS_NH_GPU_PICK`, `NS_NHS_ATTN_DEC`: docs/environment.md). Their numbers, against llama.cpp's logits on
512 tokens of the model's own text teacher-forced a token a pass (decode's kernels): Q4_K_S KL 0.0220 (0.0206 before),
top-1 94.7% (94.7%); NVFP4 0.0168 (0.0174), 96.1% (95.9%); 64-row passes the same bits as before. The greedy text is the
same with each switch off as on, but for the routing (the device's `expf`) and the norm's summation order.

The NVFP4 file on the 5070 alone stays at 36: 14 layers' experts cross gen4 x16 every token (llama.cpp's CPU experts
the same). Over both cards it is the fastest NVFP4 here: the 3060 runs its W4A8 products as the 5070 does.

## Gate

`tooling/gate-baselines.json`: `llm/nemotronh` (the Q4_K_S file on `1,0`) and `llm/nemotronh#nvfp4` (the NVFP4 file on
`0`), the gate's usual prompt, 96 greedy tokens and their top-3 log-probabilities, recorded on brainiac-nvidia.

## What is left

- **Prompt speed against llama.cpp** (2.5-4x behind). The silo's prompt attention is float32 on the CUDA cores (its cost
  grows with the context); the experts' prompt products expand each expert to half and run one GEMM an expert. A
  tensor-core attention and grouped expert GEMMs (inkling2's `pattn.cu` / `pgemm.cu` designs) are the next steps, in the
  silo.
- **Long-context decode**: 139 against llama.cpp's 141 after 22K. The decode attention reads its keys at about half the
  3060's bandwidth (138 us against 64); a tile of keys through shared memory, coalesced, is the next step.
- **Sampling with a temperature** reads the logits back and samples on the host (`Sampler::device` is not taken yet).
- **The split**: llama.cpp puts 26 layers on each card, this engine 28 on the 3060 - a prompt pass's buffers (1,024 rows,
  ~340 MiB a card) leave the 5070 no room for one more MoE layer at 64K.
- **NVFP4 on the 5070's FP4 tensor cores**: the products here decode E2M1 to int8 against 8-bit activations (W4A8, the
  same arithmetic as llama.cpp's). Native FP4 MMA (qwen4's silo) would quantize the activations to FP4 too - Xylolabs
  measured W4A4 at KL 0.121 against W4A16's 0.048.
- Drafts: these files carry no MTP block, so decode writes a token a pass.
