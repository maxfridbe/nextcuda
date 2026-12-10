# Why llamAmpere is fast: lessons for nextcuda (and nextsycl)

A running log, started 2026-12-09 on deepthought (RTX A5000 Laptop, sm_86, 16 GB, PCIe gen4 x8 to host), comparing
nextcuda's Qwen4 engine with llamAmpere v0.8.2.2 (github.com/JakeATX/llamAmpere, MIT, `~/src/llamAmpere`) on the same
file: `Qwen4-35B-A3B-ATX-12GB-3.5bpw.gguf` (llamAmpere's own AI+ types; nextcuda reads them since 2026-12-09,
`kernels/llm/nemotronh/nh_ait.cu`).

Each entry: what llamAmpere does and where; how much it is worth (measured by turning it off in llamAmpere, then by
porting it here); whether it generalizes to other models; what it needs on Intel GPUs (nextsycl).

Method: `~/llm/ab_bench.py` (same prompts and OpenAI API for both engines, thinking off, temperature 0, every prompt
tagged against prompt caches). llamAmpere's feature switches are environment variables it prints at start
(`[ON] / [OFF]` table in its log); ablations run one switch at a time through `~/llm/ab_llamampere.sh`.

## Baseline (2026-12-09), tokens/s

| | llamAmpere MTP | llamAmpere no spec | nextcuda MTP (1 draft) | nextcuda no spec |
|---|---|---|---|---|
| prompt ~750 / ~2.8K / ~10K | 219 / 731 / 1,448 | 1,618 / 2,571 / 2,776 | 843 / 907 / 825 | 862 / 939 / 862 |
| decode after ~750 / ~10K | 150 / 149 | 94 / 93 | 71 / 54 | 56.5 / 40 |

Two gaps: decode (1.7x raw at short context, 2.3x at 10K; nextcuda's falls with context, llamAmpere's does not), and
prompts (3x without speculation).

## What llamAmpere runs (its start-up table, nospec run)

Grouped by what they attack. All "0-ULP" ones claim bit-exact results against the unfused path.

- **Weight kernels for its own formats** (AI+ trellis / AI6.5NL): `GGML_CUDA_Q4_AI4_FAST` (native sm_86 512-K decode +
  direct-grouped MoE down), `Q4_AI4_MOE_GLU` (fused routed-expert gate+up+SwiGLU), `Q4F_MOEGLU_FAST` (high-occupancy
  K=2048 gate+up+SwiGLU, strided ids), `Q4F_DGROUP_M4` (no-split-K K=512 down), `Q4_AI65_GLU` (IMMA int8 tensor-core
  AI6.5NL gate+up+GLU for verify widths 2..8), `Q4F_AI5_K2048` (compile-time K AIT5_U), `Q4_HC_AIPREP` (HC-up fused
  with the H256 rotation + int8 activation prep).
- **Fusion of small decode ops**: `Q4P_HC` (+`_EXACT`) hyper-connection projections, `Q4P_EW` elementwise,
  `Q4F_GDN_NORM` gated RMSNorm epilogue + streaming state I/O, `Q4_GDNG_BF16` alpha/beta GEMV + softplus/sigmoid,
  `Q4P_GDNG` GDN gate projection, `Q4P_QKNR` QK norm + RoPE, `ROUTERGATE` router + shared-expert gate,
  `Q4_ATTN_OUT_PREP` attention-out gate + prep, `Q4F_Q8P_GLU` / `Q4F_Q8P_MMGV24` (Q8_0 fused GLU and Q+K+V at T=2..8).
- **Concurrency**: `Q4-AUX-STREAM` (80 overlap runs a graph), `GGML_CUDA_GDN_SIDE` (GDN gate/beta on a side stream),
  CUDA graphs reused (thousands a request).
- **Attention at depth**: `sjkvarn4` KV cache (4-bit, sparse "SJ-KVaRN" compact FA for gqa=8, packed 1-bit masks,
  vectorized gathers), `Q4_QSA_TOPK_SPLIT` (two-stage top-K indexer), `Q4_FA_FIXUP_FAST`.
- **Expert residency on a small card**: `LLAMA_MOE_ONEGRAPH` (GPU-side cache lookups), `GGML_MOE_PREFETCH_ASYNC`,
  `LLAMA_MOE_PREFETCH_AFTER_FFN`, `LLAMA_INK_STREAM_DIRECT` (streamed H2D from pinned host), `LLAMA_PINHOST`.
- **Speculation**: MTP with `LLAMA_Q4S_WIN` (single-split draft/verify window), `Q4S_PIPESTOP` (confidence stop, depth
  up to 3 on 16 GB), `MTP_DEVICE_FEEDBACK`, `MTP_DRAFT_FAST` (fused draft head + sampling), Q4_0 draft LM head with a
  live 2K hot vocabulary, and **copy-first** (prompt-lookup spans from prompt and reply, up to 4 tokens) - which helps
  summaries of given text a lot.
- **Memory**: PLE table streamed from NVMe on demand (not pinned in RAM).

## Techniques, read from the source

### 1. Decode matvecs on the int8 tensor cores, with the weight layout built for them

Where: `ggml-cuda/ai4-qwen4-moeglu.cu` (`k_q4f_ai4_moeglu_fast`, `k_q4_ai4_moeglu`), `ai4-kern.cuh` (`levels8_k3/k4`,
`k3_row_win`), `ai4-exp-dgroup.cu` (down).

- The AI+ formats store 16 rows together because 16 is the M of `mma.sync.m16n8k32.s8`: a 16-row slab x 32 K is one
  A fragment. Routed tokens that picked the same expert (up to 8) are the N=8 columns; at decode, one token is one
  column of eight - the tensor core still does the multiply-adds, the SM's integer units only decode.
- Each lane decodes exactly the 2 x 8 levels its A fragment holds (rows g and g+8 of one 8-column tile), straight into
  the four 32-bit A registers. The tile/fragment mapping uses the freedom that K order inside one MMA is irrelevant:
  the activations' int8 are permuted (a shuffle per 16 bytes) to match the tile order instead of moving weights.
- Bit windows a lane needs (which two stream words, which shift) depend only on its fragment row, so they are computed
  once per thread and packed in one register (`w_pack`) - no per-weight address arithmetic.
- Per warp, a two-stage `cp.async` ring: unit i of `up` loads while unit i of `gate` multiplies, and vice versa; the
  activation's next 32 bytes are fetched ahead with `__ldg`. No block barrier in the main loop.
- Gate and up share one pre-shuffled activation fragment; SwiGLU (and optionally the down projection's int8 activation
  prep) is the epilogue: one launch where nextcuda had gate, up, swiglu, quantize, down (5).
- Accumulators start at a float "magic" bit pattern (`0x4B400000`) so the int32 MMA sum turns into float with one
  subtract; `__launch_bounds__(128, 8)` caps registers at 64 for 8 CTAs/SM.
- Activations are int8 with one scale per 256 (the rotation block) rather than Q8_1's one per 32 - fewer scale
  multiplies, and the scale is exact for a whole MMA K-step.

Why it is faster than what nextcuda had (my first AIT kernels, `nh_ait.cu`: a lane walks a tile's bit stream and does
`dp4a`): the dot products leave the CUDA cores (4 x fewer instructions for the multiply-adds), decode work is shared
across the up to 8 tokens of a verify pass, loads stay in flight continuously, and five launches become two.

Generalizes: any quantized decode GEMV whose block packing matches an MMA shape. For GGUF k-quants (row-major blocks
of 256), the equivalent is decoding a 16-row group's blocks into A fragments - nextcuda's `q35_mmq` tiles already do
this for prompts; doing it at decode (N = 1..8) is the change. The "permute activations, not weights" trick applies
to every format.

nextsycl (Intel Xe): the analogue is DPAS (`joint_matrix` / ESIMD `dpas`, int8 8x8x32 per subgroup on Xe-HPG/Xe2):
M=8 rows a systolic tile, so a 16-row slab is two; sub-group size 16 lanes. Same idea: decode straight into the
joint_matrix A layout, permute the B (activation) side.

### 2. Every expert in VRAM: budget the card first, spill last

Same ATX file, same 32K context, same 16 GB card:

| | experts in VRAM | in host memory |
|---|---|---|
| llamAmpere | 10,240 of 10,240 (1,097 MiB left over) | 0 |
| nextcuda (before) | 9,089 of 10,240 | 1,151 (1.32 GiB, read over PCIe) |

nextcuda's budget took, before the experts: 600 MiB reserve, a 684 MiB arena, 192 staging slots (~230 MiB, used only
to stream host experts) and 26 KiB a token of KV (~830 MiB at 32K). llamAmpere stores KV as sjkvarn4 (4-bit, sparse)
and has no staging slab unless something spills (`MoE placement: ... stock GPU placement, expert arena and MoE cache
off`). It also decides placement after measuring the whole fit, rather than giving the experts "whatever is left".
Measured in nextcuda (CLI, 256 generated tokens, ATX): 9,089 resident 60.4 tok/s, all 10,240 resident (staging off,
200 MiB reserve) 62.5 tok/s, **+3%**. That is smaller than expected because nextcuda's adaptive swap already keeps
the hot experts in VRAM: at decode every expert read was a VRAM hit, and only prompt passes read host memory.
Residency is worth having, but it is not where llamAmpere's lead comes from. It matters much more for a cold or
shifting workload. The real constraint is fitting it beside a 32K context, which takes a compressed KV (llamAmpere's
sjkvarn4): with f16 KV, nextcuda can keep every expert only up to about 19.9K tokens of context.

Generalizes: any MoE (Qwen3/4 MoE, gpt-oss, DeepSeek, Nemotron-H MoE). Plan the memory in this order: (1) weights
that fit entirely, (2) a compressed KV sized to the context the user asked for, (3) scratch sized to the largest
pass, and only then (4) staging for a spill. If the experts fit without staging, allocate none.

nextsycl: the same plan applies. On Intel dGPUs (Arc A770 16 GB, B580 12 GB) host reads go over PCIe 4 x16 or x8 as
well, and an iGPU shares system memory, so residency stops mattering there. Use `sycl::ext::intel::info::device::free_memory`
for the budget.

## Ablations (llamAmpere, one switch off at a time)

Run 2026-12-09 by `~/llm/ablate_llamampere.sh`, ATX 3.5 bpw, 32K context, no speculation, temperature 0. Columns:
prompt tok/s and generation tok/s for a ~750-token prompt, the same for ~10K, then chat generation. Baseline ran
twice (first and last); run-to-run noise is about +-1.5 tok/s for generation and +-3% for prompt.

| switch off | pp 750 | tg 750 | pp 10K | tg 10K | chat tg | verdict |
|---|---|---|---|---|---|---|
| (baseline) | 1590 / 1564 | 95.5 / 96.0 | 2822 / 2785 | 92.8 / 94.8 | 94.6 / 96.6 | |
| **CUDA graphs** (`GGML_CUDA_DISABLE_GRAPHS=1`) | 1633 | **73.3** | 2799 | **71.5** | **71.8** | **-23 tok/s: the biggest single lever** |
| **Q4P_EW** (fused small elementwise/copy/norm/scatter ops) | **1125** | **80.4** | 2588 | **84.4** | **77.5** | **-15 tg, -30% prompt** |
| **Q4F_GDN_NORM** (fused GDN norm) | **1300** | 88.7 | **2292** | 88.5 | 94.1 | -7 tg, -18% prompt |
| **Q4P_HC** (fused hyper-connection mixing) | 1491 | 90.5 | 2788 | 89.3 | 90.6 | -5 tg |
| Q4_AI4_MOE_GLU (fused expert gate+up+SwiGLU) | 1535 | 92.1 | 2759 | 90.0 | 92.3 | -3 tg |
| Q4_AUX_STREAM | 1693 | 92.1 | 2781 | 91.1 | 92.3 | -3 tg (prompt +6%) |
| Q4_AI4_FAST, MOEGLU_FAST, DGROUP_M4, AI5_K2048, HC_AIPREP | | | | | | within noise |
| GDNG(_BF16), QKNR, ROUTERGATE, ATTN_OUT_PREP, Q8P, SMALLGEMV, VGEMV_EXP, MU, QSA_TOPK_SPLIT, SJKVARN_COMPACT, GDN_SIDE, GDNR_COLS | | | | | | within noise |
| LLAMA_MOE_ONEGRAPH, GGML_MOE_PREFETCH_ASYNC | | | | | | no-ops here (all experts resident) |
| KV f16 instead of sjkvarn4 | 231 | 89.5 | 1829 | 92.5 | 94.1 | prompt collapses (KV no longer fits beside the experts) |

What it says:
- **Launch overhead is the main cost.** Graphs alone are worth 23 tok/s. The fused small ops (EW, GDN norm, HC) are
  worth about 27 more, and mostly for the same reason: fewer launches per token. A decode token of a 40-layer hybrid
  model runs over a thousand small kernels. At about 4-5 us of host and launch cost each, that is longer than the arithmetic.
- **The expert-kernel variants are nearly free to lose once one good tensor-core version exists.** Their individual
  switches only fall back to a sibling fused kernel, so each one alone shows little.
- Even with graphs off, llamAmpere (73 tok/s) beats nextcuda (56). The rest of that gap comes from expert residency
  (technique 2) and fusion.

Port order for nextcuda that follows from this: (1) one CUDA graph per decode/verify step, reused across steps;
(2) every expert in VRAM; (3) fuse the small elementwise ops around GDN/HC/norms; (4) the tensor-core expert kernel.

## Ports into nextcuda

CLI decode measurements (`nextcuda generate`, ATX, "Write a long story about a lighthouse keeper.", 256 tokens, no
speculation, greedy), each change on top of the one before:

| step | tok/s | change | files |
|---|---|---|---|
| start (dp4a AI+ products, unfused DeltaNet/shared expert, no graphs, 9,089 experts resident) | 60.4 | | |
| all 10,240 experts resident (staging off, 200 MiB reserve; only fits ~19.9K context with f16 KV) | 62.5 | +3% | env only |
| routed experts on the int8 tensor cores (technique 1, port of `k_q4f_ai4_moeglu_fast`) | | +8% on the server A/B (56.9 -> 61.7) | `nh_ait.cu` `ait3_moe_mma_k`, `lib.rs` `ait_moe` |
| AI+ types through the fused decode products (`ns_qw4_mv`): DeltaNet qkvz+ba, prep in one kernel, shared gate+up joined | 62.7 -> 67.5 | +7.6% | `qw4.cu` `mv_ait` |
| one CUDA graph per decode pass (re-captured each token, `cudaGraphExecUpdate`) | 68.1 -> 69.9 | +2.7%, identical text | `ns.cu` `ns_capture_launch_keep`, `lib.rs` `pass` |

| sparse attention split over the selected keys for decode rows (flash decoding) | 10K ctx: 46.3 -> 64.6 | **+39% at long context** | `qw4.cu` `sparse_attn_split_k`, `sparse_combine_k` |

### Long-context decode: one token's attention ran on 2 SMs

nextcuda's decode fell from about 69 tok/s to 45 once the context passed QSA's 2,051-token dense window. llamAmpere stayed flat.
Per-part timing at 10K: QSA took 9.4 ms of a 23 ms token, and inside it sparse attention took **717 us per layer**,
against about 10-20 us of memory traffic (2,051 selected keys x 2 KV heads, f16, about 4 MB). The kernel launched
`T x KV heads` blocks, which is 2 blocks for one decode row on a 48-SM card, and each thread walked all 2,051 keys in
order. Splitting the keys 32 ways (64 blocks, each with its own max and sum, then a small combine kernel) fixed it.
Accuracy against the per-head reference is about 1e-5 on values up to 4.

Server A/B after it (and after allocating the split's scratch at load: a scratch first needed inside a graph capture
cannot be allocated there, and the guard silently fell back to the old kernel, so allocate at load, not lazily):
no-spec decode at ~750 / ~10K context 68.5 / **63.5** (was 68.9 / 45.7); MTP 74.3 / **73.3** (was 76.0 / 57.5).

Generalizes: **any attention kernel whose grid is (rows x heads) starves at decode when the heads are few (GQA, MLA,
2-8 KV heads).** Check every engine's decode attention for this: the grid must scale with keys, not only rows and heads.
nextsycl: the same split works with a work-group per (row, KV head, split) and a combine kernel. On Xe, also keep
the per-split key count high enough that a work-group's sub-groups each own several keys.

| draft head over the first 65,536 vocabulary rows (llamAmpere's draft shortlist; a view, no copy) | 72.0 -> 74.7 (1 draft) | +3.7%, acceptance unchanged (99/156 vs 100/155) | `lib.rs` `draft_head`, `NS_QW4_DRAFT_VOCAB` |
| AI+ decode products 4 columns a weight pass (was 2): a 3-draft verify reads the weights once | t=4 pass 25.8 -> 21.1 ms | 3 drafts now win: 81.5 vs 75.7 (1 draft) | `nh_ait.cu` `ns_nh_ait_mmvq` |

| fused HC (gate+inject product with its activations, then the up-mix) for verify rows too (was one row only) | 75.7 -> 78.6 (1 draft), 81.5 -> 81.8 (3) | +4% / +0.4% | `lib.rs` `hc_read`, `fusable_rows` |

Server, full bench, MTP with 3 drafts (card `qwen4-35b-a3b-atx35-16g`): tg **87.6 / 93.2 / 85.2** at ~750 / 2.8K / 10K,
chat **90.1** (start of the day: 71.1 / 54.9 / 54.4 / 70.0; llamAmpere 150 / 167 / 149 / 168).

### Speculation: a verify pass must cost about the same as one row

llamAmpere drafts up to 3-4 tokens. nextcuda drafted 1, and deeper was slower. Measured pass time by rows: t=1 12.4 ms,
t=2 18.1, t=3 25.1, t=4 25.8. Each extra row re-read weights (the AI+ product took 2 columns a pass) and
dropped out of the fused one-row paths. **Speculative decoding pays only if a verify pass of k+1 rows costs close
to one row. Every decode kernel must take N up to 4-8 columns per weight read** (llamAmpere: the tensor-core kernels
with N = 8). Still open in nextcuda: t=2 costs 5.7 ms more than t=1, because HC, DeltaNet and the shared expert use their
unfused paths above one row, and the conv kernel needs a strided-input form first.

The draft step is a small model's forward pass: make its head cheap. Scoring 65,536 of 248,320 rows costs 4x
less and accepts the same tokens, because the low BPE ids are the frequent ones.
nextsycl: both carry over unchanged. The draft shortlist is a row view (16-row aligned for AI+).

### Why fusion was missing: a format gate, not a missing kernel

nextcuda already had fused one-row paths for DeltaNet, the shared expert and HC (`fusable()`), but they ran only for
types its float-input matvec (`ns_qw4_mv`) took. A new weight format (AI+) silently fell back to the unfused path,
which needs twice the launches and recomputes the input quantization per product. **Lesson: when adding a weight
format, add it to every fast path's support predicate, and log which path a layer takes at load.** It was invisible
in the output and cost 7.6%.

### Why graphs were worth 23 tok/s to llamAmpere and 2.7% to nextcuda

Measured per decode token in nextcuda: the host queues the 40 layers in about 3.8 ms, and the GPU needs about 14 ms.
nextcuda is GPU-bound, so graphs only remove the small gaps between kernels. llamAmpere is ggml: without graphs, its
per-node scheduling makes it host-bound, so graphs remove most of a token's time. **Before porting graphs to an engine,
measure host time per pass against GPU time per pass. Graphs pay in proportion to how host-bound the engine is.**
(Graph pitfalls hit here: a stream sync, even one for debugging, invalidates the capture. Allocate on a row count's first
pass, which runs uncaptured.)

**Correction (later the same day):** the conclusion above was wrong. Re-capturing the graph every pass is not free:
the GPU sits idle while the host records 1,450 launches and updates the executable (1.3-2.7 ms a pass), so that host
time adds directly to every token. Launching without a graph overlaps host and GPU, so it hides most of it. The win
comes from **replaying one graph unchanged**, which needs every per-pass value out of the kernel arguments. See
"Replay, not re-capture" below.

### What remains: GPU time

nextcuda needs about 14 ms of GPU time per token against llamAmpere's ~10.5 ms (94 tok/s). Per-part times are next.

## Second round (2026-12-09 evening): from 68 to 88.5 tok/s without speculation

CLI, `generate --max 256`, greedy, same prompt. Each step is on top of the one before:

| step | no spec | 3 drafts | where |
|---|---|---|---|
| start of the round | 70.8 (server 68.5) | 85.3 | |
| greedy picks on the GPU (argmax kernel, 4 bytes a row read back instead of 1 MB of logits and a host scan) | 70.8 (was ~66) | 85.3 (was 81.8) | `lib.rs` `pass_x(pick)`, `Sampler::greedy` |
| replay one CUDA graph unchanged (the position in device memory) instead of re-capturing every pass | 74.8 -> 79.5 | 85.8 -> 89.7 | `ns.cu` `ns_graph_launch`; `*_dp` kernels; `lib.rs` graph keys |
| AIT5_U dense products on the int8 tensor cores (port of `k_ai5_verify_imma`) | 72.4 -> 78.6 | 89.7 -> 95.1 | `nh_ait.cu` `ait5_mma_k` |
| AI65NL dense products on the int8 tensor cores (port of `k_ai65nl_verify_imma`), both in fragment byte order | 78.6 -> **88.5** | 95.1 -> **108.1** | `nh_ait.cu` `ai65_mma_k`, `ait_prep_k<FRAG>` |

llamAmpere on the same file: 94 without speculation, 150 with MTP.

### Replay, not re-capture

A graph can be replayed as-is only if no kernel argument, grid size or buffer size changes between passes. A debug
fingerprint (`NS_GRAPH_FP=1`: every captured node's function, grid, block, shared memory and each argument's bytes
via `cuFuncGetParamInfo`, compared with the previous capture of the same graph) listed exactly what changed between
two decode passes: the position `p0` in `qk_norm_rope`, `kv_store` and `attn_decode`, one memcpy into the indexer's
key cache at row `p0`, and a launch that only happens when a 16-token indexer group completes. Fixes:

- the position lives in a device `int64` written by a one-thread kernel before each pass; the `*_dp` kernel variants
  read it (`qk_norm_rope`, `kv_store`, the indexer's compress / scores / select, a copy-at-row kernel);
- grids and scratch that grow with context are sized for a 256-token bucket (`kvb`); split-attention blocks and
  indexer groups past the live position exit early or score -inf;
- the conditional indexer-compress launch always runs and decides on the device;
- the graph key is (rows, the session's buffer addresses, bucket, dense/sparse), so a new session or bucket records
  once and then replays.

With those, the fingerprint shows zero differing nodes over hundreds of passes, the text is byte-identical to
re-capture, and the host's per-pass time drops from ~1.3-2.7 ms to one `cudaGraphLaunch`.

**Generalizes to every engine:** capture-per-step costs host time the GPU waits through. Put anything that changes
per step (positions, lengths, token ids) in device memory and size grids for a bucket. Build the fingerprint tool
first: it turns "why can't I replay" from guesswork into a list. nextsycl: SYCL graphs (`command_graph`) have the same
rule, since kernel arguments are recorded at finalize. Positions must be read from USM, not passed by value.

### Dense AI+ products on the tensor cores

A microbenchmark of every decode product shape at 1, 2 and 4 rows (`~/nextcuda/build/mb/mb_mv.cpp`) found:

- the dp4a AIT5 product (DeltaNet qkv+gate 2048x12288, attention q) cost 56 / 82 / 157 us at 1 / 2 / 4 rows. Its
  5-bit trellis decode plus dp4a is ALU-bound, so each extra row adds a full row of dot products;
- small AI65 products (k, v, the shared expert) took ~20 us for under 1 MB: two launches each (quantize, product) and
  a dp4a kernel that never reaches bandwidth.

llamAmpere decodes each 16-row slab once into `mma.m16n8k32.s8` A fragments: the up-to-8 rows are the N columns, so
rows 2-8 are nearly free, and a lane's activation bytes arrive as one 16-byte load a 64 columns, because its
activation prep writes int8 in **fragment byte order** (`rq4::quantize_act_regs`). Ported both kernels and the prep:
qkv_gate 51 us at 1-8 rows (was 56-304), attn_k 9.6 us (was 18.9), ssm_out 26 (was 32), head 1,095 us (was 1,378).
Results match the dp4a path to 0.8% relative RMS (per-256 against per-32 activation scales).

**Generalizes:** for any block-quantized format whose packing can be decoded per MMA fragment, the dense decode
products belong on the tensor cores as soon as speculation (verify width > 1) is on. dp4a kernels look fine at one row
and fall apart at 4. nextsycl: Xe's DPAS (`joint_matrix` int8, M=8 rows x K=32) is the counterpart. The prep should
emit DPAS's B layout, as here.

### Measuring without a profiler

Nsight and CUPTI are off-limits on this machine, so the tools were:

- `NS_QW4_TIME=gpu` with `NS_PROFILE=gpu`: CUDA events recorded at part boundaries, as external event nodes inside
  the captured graph (`cudaEventRecordWithFlags(..., cudaEventRecordExternal)`), so parts are timed under the real graph;
- `NS_QW4_PROF=1`: wall time of the verify pass by rows and of drafting;
- standalone microbenchmarks against the shipped library (`mb_mv.cpp`, `check_mma5.cpp`).

## Third round (2026-12-09 night): no-spec at parity, speculation at 85%

Same file and card (RTX A5000 Laptop, 16 GB). llamAmpere's numbers come from its server bench. nextcuda's come from the
same prompts run through the CLI (`generate --effort none`), because the service could not be redeployed from the session.

| | llamAmpere | nextcuda before | nextcuda now | now / llamAmpere |
|---|---|---|---|---|
| no spec, lighthouse 256 | ~94 | 88.5 | **92.0** | 98% |
| MTP prose ~750 | 150 | 87.6 (3 drafts, server) | **130.7** | 87% |
| MTP prose ~2.8K | 167 | 93.2 | **130.5** | 78% |
| MTP prose ~10K | 149 | 85.2 | **127.2** | 85% |
| MTP chat x3 | 168 | 90.1 | **135.0** | 80% |

Acceptance is not the gap. On chat, llamAmpere accepts 761 of 1,022 drafts (74.5%) and nextcuda 762 of 1,041 (73%).
The gap is the cost of a step: about 15.5 ms per verify-plus-draft cycle for llamAmpere, about 17.5 ms for nextcuda.

What moved the numbers, in order:

- **The MTP layer's time was being booked to the wrong parts.** The MTP layer is a QSA layer, so its marks landed in
  "qsa q" and swallowed the host time between steps. That made the "qsa q" anomaly from the second round look like 282
  µs per layer. Booking the MTP work as its own parts ("mtp cache rows", "mtp draft step") made it disappear. Lesson:
  any timing scheme keyed by label needs one label per call site, or shared code books other code's time.
- **The expert cache's upkeep sorted every slot on every pass**, even with nothing to swap in. That cost 0.3–0.4 ms of
  host time per pass while the GPU waited. Returning early when no host expert is hot, and partial-sorting only as many
  cold slots as swaps allowed: no-spec 88.5 -> 92.0. llamAmpere's equivalent is device-side (`LLAMA_MOE_ONEGRAPH`).
  Sweeps showed the swaps themselves are worth keeping: no swaps 115 tok/s, swaps every pass 128.
- **The verify pass's rows through the fused decode products.** The fused paths (DeltaNet qkv+z and beta+alpha, the
  shared expert's gate+up, the HC up-mix) took one row only, so a 2–4 row verify pass fell back to separate products.
  Taking up to 4 rows (weights read once for all rows, strided copies to un-interleave): 4-row verify 18.9 -> 16.8 ms,
  3 drafts 110 -> 122 tok/s. This is llamAmpere's `Q8P_GLU` / `Q8P_MMGV24` / `Q4P_HC` idea: the T=2..8 shapes get their
  own kernels, not the T=1 kernel run T times.
- **PIPESTOP** (`common/spec-pipestop.h`, llamAmpere's qwen4 defaults 0.88 / 0.70 / minimum 1). Stop drafting once the
  drafter's own top-1 probability q falls below 0.88, or prod(0.25 + 0.75 q) falls below 0.70. A weak draft costs a
  draft step plus a verify row and seldom survives. 122 -> 128. The rule needs the softmax probability of the argmax: one
  more pass over the draft logits in the argmax kernel. Threshold sweeps (0.7–0.95) were flat, so the defaults stay.
- **The draft head as Q4_0 over llamAmpere's curated shortlist** (`docs/mtp-vocab/flash_next_65536.txt`, built-in
  "flash-next-65536"; `NS_QW4_DRAFT_MAP`). The rows are made once at load from the AI65NL head's own products with unit
  rows (8 columns per product, a 32-column block at a time), quantized as ggml's `quantize_row_q4_0`: 72 MiB in 0.31 s.
  Draft call 1.61 -> 1.49 ms. Acceptance was identical to the first-65,536 ids on the test prompt.
- **A draft step as one CUDA graph** (position in device memory, keyed by streams address, MTP cache, bucket and dense
  flag). Output is identical. Draft call 1.62 -> 1.46 ms: launch overhead was a smaller share than estimated.
- **Column-blocked short products** (`mv_split_ro_k`, 2 output rows per block). The HC gate (8192 -> 260, Q8_0) at T=4
  is bound by reading the activations from L2: every block reads all T rows of x. 24 -> 21 µs. A Q8_1 + dp4a variant
  measured the same (14.8 vs 15.6 µs on a clean bench), so the int8 path is not the fix. The fix is fewer blocks reading
  x: split-K with many output rows per block.

Where a 4-row verify pass still loses time against a 1-row one (device µs per pass, 3 drafts):

| part | t=1 | t≈4 | note |
|---|---|---|---|
| hc read | 2,120 | 3,894 | 80 calls; activation reads from L2 (above) |
| moe experts | 1,995 | 4,048 | already grouped by expert; time follows unique experts. At t=1 only ~200 GB/s: 8 launches per layer |
| deltanet | 3,049 | 3,878 | 3 strided copies per layer at t>1 could go |
| adapt | 113 | 614 | worth it (above) |
| mtp cache rows | – | 433 | run eagerly after the graph; could join it |
| mtp draft steps | – | 1,430 | ~0.7 ms per step: a whole QSA layer + MoE + 3 HC reads + 72 MiB head |

The next levers, roughly by size: a verify pass with fewer launches per MoE layer, and HC products split over K. Then
the MTP cache rows inside the verify graph, and DeltaNet without the strided copies.

## Fourth round: like-for-like with a warm server

llamAmpere's server measured on clibench's exact prompts (`llamA_same.py`, the same tags), and nextcuda's own `llm serve`
on the same prompts twice (the second pass warm):

| scenario | llamAmpere | 5% floor | nextcuda CLI | nextcuda server (warm) |
|---|---|---|---|---|
| prose ~750 | 149.8 | 142.5 | 136.3 | **145.4** |
| prose ~2.8K | 166.3 | 158.7 | 135.6 | 139.0 |
| prose ~10K | 150.3 | 141.6 | 130.7 | 137.8 |
| chat x3 | 170.0 | 159.6 | 145.8 | 146.9 |

Acceptance is the same on both (e.g. 10K #3: 154/194 against 153/207). The gap is per-step cost, and it grows with
context: at short context both take ~16.5 ms a step, at 10K llamAmpere 16.6 and nextcuda 18.2.

What this round changed:
- **A server's graphs grew until `cudaGraphInstantiate` ran out of memory** (HTTP 500 after a few requests): verify and
  draft graphs were kept one per context bucket, forever. Now the slot key leaves the bucket out, a new bucket
  re-captures into the same exec (`cudaGraphExecUpdate`), and at most 16 are kept. Lesson: **any graph cache keyed by
  something that grows with the context is a leak** (llamAmpere pads its KV to 4096 so its shapes rarely change).
- **The indexer's top-k by radix select** (4 passes of a 256-bin histogram) instead of 32 bisection steps, each a block
  reduction over every group. Identical selection; no-spec at 2.8K 84.8 -> 87.8 tok/s.
- **Sparse attention's score loop**: the query slices in registers (from shared memory each lane's 8 consecutive floats
  were an 8-way bank conflict every key) and the 8 heads' shuffle reductions interleaved; the value loop loads 8 keys at
  once. Microbench (2,048 keys, Hq 16 / Hkv 2): T=1 50.7 -> 37 us, T=5 124 -> 109 us.
- **Copy-first** (llamAmpere's `speculative-copy.h`, its qwen4 defaults): no effect on these prompts (summaries do not
  quote 8+ tokens verbatim), kept as llamAmpere ships it.

Tried and dropped:
- **A union gather for verify rows** (each selected key read once for all rows): 2x slower. The per-(row, head) score
  reductions, not the key reads, are its cost, and its 64 blocks starved the card. More splits per head did not help.
- **The HC norm folded into the gate product** (llamAmpere's hc-q4p down kernel): -0.4 ms of event-timed device time
  at T=1, but no tok/s change under graph replay (the norm launch it removes costs little inside a graph), and the
  per-stream accumulators spilled at T > 1. **Event timing inflates small kernels; check a fusion under graphs first.**
- **More sparse-attention splits (64, 128)**: no change.

Where the per-step gap is (2.8K, ~3 rows a step: llamAmpere ~15.3 ms, nextcuda ~17.9 ms): our marginal cost per verify
row is ~2.5 ms against llamAmpere's ~1.9. Per row, routed experts +845 us (gate+up ~280 GB/s, down ~220 GB/s against
448 peak: llamAmpere's `DGROUP_M4` down kernel is the next port), HC read +477 us (L2-bound activation reads),
DeltaNet +340 us. Sparse attention + select add ~1.1 ms a verify pass at 2.8K-10K: llamAmpere reads a 4-bit KV
cache (SJ-KVaRN 4/4) there, a format port.

## Fifth round: prompt reading and the chat cache

### Prompt reading (CLI, `--max 1` per-part timing, NS_QW4_TIME_PROMPT=1)

| prompt | before | after | llamAmpere |
|---|---|---|---|
| ~2.8K tokens | 893 tok/s | **1,869** | 2,571 |
| ~10K tokens | 1,386 | **1,967** | 2,776 |

| part at 2.8K | before (ms) | after (ms) | change |
|---|---|---|---|
| routed experts | 1,541 | 416 | grouped int8 tensor-core GEMM over all experts |
| dense attention (2 of 3 chunks) | 179 | 12 | 8 query heads a key head on the tensor cores |
| sparse attention, 10K (8 chunks) | 2,265 | 267 | masked tensor-core flash attention (+ the mask build) |

- **Routed experts of a prompt pass ran one expert at a time**: per expert, its three matrices dequantized to half, a
  cuBLAS product of ~32 rows, a scatter, and a host read-back of the routing each layer (~2,000 launches a layer).
  Now (llamAmpere's `ai23_launch_id_gemm`): the routes sorted by expert **on the device** into tiles of 64, then one
  launch a matrix, a block per (64 output rows, tile), each warp decoding its 16-row slab once per 128 columns for up
  to 8 MMAs of 8 routes. ~1% relative RMS against the f16 path (int8 activations, a scale a 256).
- **The tensor-core attention refused 8 query heads a key head** (Qwen4's QSA: 16 / 2). One warp a query head holds the
  queries' fragments and 256 output features (~255 registers a thread), so 8 warps fill the register file and the
  limit was 6; Qwen4 silently ran prompts on the float32 kernel. Two blocks of 4 heads each (each reads the key tiles)
  fix it. **Lesson: a fast path's shape gate can exclude the very model you are tuning; log which path a layer takes.**
- **Sparse attention over prompt rows gathered each row's 2,051 keys**: ~4 GB of reads a 1,024-row chunk. llamAmpere
  runs it as ordinary flash attention with a per-row mask. Here: the selection lists become a bit mask (a key a bit, a
  32-key tile one word a row), each block of 16 rows lists the tiles any of its rows chose, and the tensor-core kernel
  walks that list, unselected keys at -inf. Same key set per row.

### The chat cache: lessons from llamAmpere's server (tools/server/server-context.cpp)

Open WebUI sends each turn's history with the earlier answers **without their thinking**, and the Qwen template drops
an old turn's thinking too. The session holds the reply as generated (thinking included), so the next prompt matches
only up to where the reply began: every turn re-read the whole previous answer (5-8K tokens a turn in a long chat,
10-14 s at the old prompt speed). What llamAmpere does about it:

| technique | what it does | nextcuda |
|---|---|---|
| **warm prefill** (`--warm-prefill`, on in its card presets) | after a reply, renders the next request with two placeholder user turns ("A", "B"), keeps their common token prefix less one token, and reads it on the same slot in the background; any new request stops it at the next ubatch | **ported** (`NS_WARM_PREFILL`, default on): turn 2 of a 2.8K chat read 17 tokens instead of 381 |
| placeholders of the right kind | a tool result after a tool call, else a user turn: Qwen keeps the reasoning of an assistant turn after the last user message, so the two kinds render the reply differently | user turns only; tool-call replies are skipped |
| the last turn left unsealed | idle KV compression leaves the generated turn alone, since the next request re-renders it | n/a (no KV compression) |
| checkpoints at turn boundaries | a recurrent model cannot roll back, so it saves states at fixed spots and restores the nearest one | already: first turn's end, last user turn, reply start, prompt end |
| checkpoint gap control (`LLAMA_RTB_CKPTGAP`) | spreads checkpoints over a long prompt so an edit in the middle resumes near it; evicts the one leaving the smallest gap | not yet |
| RAM + disk prompt tiers sized from host memory | `--cache-ram` from total RAM, disk tier with a free-space guard, restored after a restart | already (prompt-cache-mib, cache-dir, disk GiB) |
| checkpoint buffers prefaulted on a helper thread | a fresh multi-hundred-MiB buffer costs page faults on the main thread while the GPU idles (~75 ms for 195 MiB) | not yet |

**Generalizes:** any engine behind a chat UI that strips reasoning should re-read the reply as the template renders it
right after answering, while the user is reading. It costs idle GPU time only and turns each follow-up's prompt read
into a few tokens.

## Sixth round: the 4-bit attention cache and long context (494K)

nextcuda kept the attention cache in f16 (26-28 KiB a token) all along; llamAmpere keeps SJ-KVaRN 4/4 records
(`sjkvarn4`). At a 32K session the f16 cache pushed ~1,100 experts out of VRAM, and 494K did not fit at all. The port:
`NS_QW4_KV=sjk4` (the Ampere card preset turns it on): groups of 128 tokens sealed into 4-bit records (K per channel with
token scales, V per token with channel scales, 16 balancing iterations, a 256-point Hadamard rotation; 35,072 bytes a
group and KV head), the first 128 tokens f16, attention reading the records in place.

| 32K card, 10K prompt | f16 cache | 4-bit, first port | 4-bit now |
|---|---|---|---|
| cache a token | 28 KiB | 14 KiB | **6 KiB** (llamAmpere ~6) |
| experts in host memory | 1,194 | 847 | **774** |
| prompt | 2,087 tok/s | 1,704 | **2,089** |
| decode | 149.0 | 127.6 | **148.5-152** |
| perplexity (9.4K tokens) | 5.701 | - | 5.699-5.705 |

| 494K prompt (needle at the start) | nextcuda first run | nextcuda now | llamAmpere |
|---|---|---|---|
| fits | crashed at 393K | yes | yes |
| prompt | ~420 tok/s | **1,466 tok/s** (337 s) | 1,976 (250 s) |
| decode | - | 55-64 tok/s | 65 |
| needle | - | correct | correct |

What made the difference, each measured before and after:

- **A 4,096-token f16 tail** (`NS_QW4_SJ_TAIL`). llamAmpere seals only positions older than its staging tail; sealing
  everything past a 16-token margin put the recent context (what attention leans on most) through 4 bits. 10K decode
  127.6 -> 134.5.
- **The draft (MTP) layer's cache stays f16 up to 128K** (`NS_QW4_SJ_DRAFT`). llamAmpere never puts its draft cache in
  SJ-KVaRN (per-token tq5_0 K / turbo4 V). Sealed, drafts were accepted 147/197 against 162/199 with the same perplexity.
  10K decode 134.5 -> 148.5 (f16: 149.0). Past 128K it is still sealed: porting tq5/turbo4 is open.
- **f16 indexer group keys** (were f32): 1.4 -> 0.7 KiB a token over the 11 layers, perplexity unchanged.
- **Tensor-core indexer scores**: prompt rows 32 x 64 groups a block, decode rows 8 x 128 (each group key read once for
  all the pass's rows). Was a warp a (row, group) on the float cores: 34% of a 128K prompt. 128K prompt 888 -> 1,447.
- **Two-stage split selection** (llamAmpere's `QSA_TOPK_SPLIT`): a decode pass has ~5 rows, so a block a row left most
  SMs idle over 123K groups. Chunks keep their top 512 in parallel, then one block a row picks from the candidates; exact
  (identical output). 128K decode 98.7 -> 102.6.
- **Per-row tensor-core sparse attention for prompts** (`sparse_rows_mma_k`). The masked kernel ran a block of 16 rows
  over the union of the keys its rows selected; neighbouring rows pick different groups, so a block walked 8-20x a row's
  2,051 keys, growing with the context (measured: 2.6K keys a block at 2K context, 21K at 32K). Packing the union in
  position order (llamAmpere's compact step) did not help on its own: the inflation is the rows' disagreement, not the
  tile size. Now: the chunk's selected positions packed and decoded once (`sj_union`, `sj_gather_union`), then a block a
  (row, KV head), the 8 query heads one m16 operand, only the row's own keys. Rel RMS 1e-4 against the float kernel.
  128K sparse attention 23.6 s -> 7.4 s; 494K prompt 918 -> 1,466 tok/s. llamAmpere's own prompt speed is nearly flat
  with context (2,521 tok/s at 53K, 1,714 at 446K, from its log): **if an engine's prompt speed falls with context, look
  for work that scales with something other than a row's selection.**
- **The MTP layer fed whole passes** (was 64-row pieces: 16 indexer + MoE calls a chunk). 128K 4.9 s -> 3.0 s.
- **Long mask rows**: a row's selection mask in shared memory capped it at 393K positions; built in global memory past it.

Tried and not taken:

- **Prompt chunks of 2,048** (llamAmpere reads 4,096): +7-10% prompt speed, but the arena grows 684 -> 1,225 MiB on a 32K
  card and decode loses 13% (484 more experts in host memory). llamAmpere lends the prompt arena to the expert cache once
  the prompt is read (`CACHELOAN`); without that, 1,024 stays.

Still open at long context: the indexer selection over 123K groups in prompt passes (8.7 ms a layer-chunk at 494K),
host paging of cold records (llamAmpere keeps 32K positions on the card and pages the rest from pinned memory, so VRAM
goes to experts), and the draft cache past 128K.

**Lesson about the process:** the 4-bit cache was the largest single item in the gap and was deferred as "a format port"
without computing what the f16 cache cost in experts. Price a deferred item in the engine's own currency (here: experts
in VRAM) before ranking it. And when porting a format, port its policies too (the staging tail, the draft cache's own
format): the bits were right, the rules around them were not.

## Carrying over

The portable, impact-ordered summary for other engines and MoE models is `moe-decode-playbook.md`.

### Other models in nextcuda
### nextsycl (Intel)

## Seventh round: verify rows and long-context decode

| Change | Measure | Before | After |
|---|---|---|---|
| Decode/verify sparse attention on the tensor cores (`sparse_split_mma_k`, `NS_QW4_SPARSE_DEC_MMA`) | ms a pass, 1 / 5 rows | 11.28 / 18.49 | 11.17 / 17.77 |
| same | clibench prose ~2.8K / ~10K / chat x3 (tok/s, same drafts accepted) | 146.2 / 140.7 / 167.2 | 151.6 / 148.1 / 167.3 |
| HC up-mix a warp a column (`NS_QW4_HC_SPLIT=2`) | ms a pass, 5 rows | 19.0 | 18.1 |
| sjk4 records in pinned host memory past 64K (`NS_QW4_SJ_HOST`) | 494K: experts in VRAM / decode tok/s / prompt tok/s | 6,418 / 48.6 / ~1,490 | 9,032 / **85.8** / 1,416 (llamAmpere: 65 decode) |
| same | 128K decode / prompt | 83.4 / 1,840 | 87.6 / 1,776 |

- A 1-row pass is 11.2 ms against a 6.3 ms bandwidth floor (2.0 GB of dense weights + 0.4 GB of experts + DeltaNet state). The pass has 1,428 kernels, but removing 160 trivial ones (`ptr_offset`, the injection copies) changed nothing measurable: the overhead is in the mid-size products running at 120-280 GB/s (HC read, shared expert, routed experts at one row), not in launch count.
- The old decode sparse attention was issue-bound (one warp a key, a shuffle reduction a head a key): 54 us a layer at one row for ~1 MB of cache, +27 us each extra row.
- The draft cache past 128K stays sjk4: at 494K it accepted 39 of 45 drafts, llamAmpere's tq5_0/turbo4 40 of 46 - no port.

Tried and not taken: the HC gate split over K (slower in the graphs at every row count); the HC read fused with its norm and an atomic-arrival finish (`NS_QW4_HC_FUSE=1`: faster under the timing marks, 0.1-0.5 ms a pass slower in the graphs - the norm launch is nearly free in a graph, the finishing block's serial tail is not).

Process: the rows-bench's head shows +0.28 ms a row that real decoding does not pay (it reads every row's logits to the host; greedy decoding takes the argmax on the GPU). Sampled decoding (temperature > 0) does pay it: device-side sampling is the fix, not yet done.

## Eighth round: the 5-row verify pass, the n-gram join, a fair benchmark

| Change | Measure | Before | After |
|---|---|---|---|
| Short decode products at 5-8 rows four output rows a block (`NS_QW4_MV_RO`) | ms a pass, 5 rows | 17.62 | 17.36-17.52 |
| Exact 5-row kernels (short and warp products, HC up-mix; `NS_QW4_EXACT5`) | ms a pass, 5 rows | 17.36 | 17.04 |
| The graph split at the n-gram layer: layer 0 launched while the host joins the n-gram reads (`NS_QW4_GRAPH_SPLIT`) | host time before a verify pass's launch / ms a pass | 0.25 / - | 0.02 / -0.13 (greedy text byte-identical) |
| all three | clibench prose ~750 / ~2.8K / ~10K / chat x3 (same drafts accepted) | 144.4 / 152.1 / 148.2 / 168.1 | 145.8 / 154.0 / 150.0 / 170.1 |

- The clibench numbers start a process a prompt; llamAmpere's are one warm server. `generate --prompt-files` runs the same 12 prompts in one load (`clibench_warm.py`): 148.6 / 158.4 / 151.4 / 171.8 against llamAmpere's 149.9 / 166.5 / 151.7 / 164.3-170.0 - every row within 5% (prose ~2.8K 95.1%). The ~2.8K gap is one prompt (#3: ours 152.4 warm, llamAmpere 173.3 warm but 137.8 from a fresh server - its rate on that prompt depends on what ran before).
- In-graph costs measured by launching a kernel twice (the second reads its weights from L2 where they fit): HC norm 3 us a call, HC gate 5.4, HC up-mix 9; routed experts at one row gate+up 22 us a layer (6.5 MB, ~300 GB/s), down 11 (3.3 MB).
- Verify passes are ~85% of a 2.8K generation; half of them verify one draft (t=2). The draft policy (llamAmpere's adaptive depth, copy-first, PIPESTOP 0.88 / 0.70) is at its best: 0.80, 0.75, 0.93 and off were all slower.

Tried and not taken:
- HC gate on int8 activations (`hc_q8_k`, `NS_QW4_HC_Q8=N`, kept opt-in): 0.15-0.3 ms a pass faster at 3-5 rows, 0.3-0.5% relative difference on the gate; chat x3 accepted fewer drafts (812 -> 769 of ~1030). On int16 activations (dp2a, 2e-5 relative) and on float ones in the same layout: no faster than `mv_split_ro_k` - the int8 gain was the activations' bytes.
- HC norm folded into the gate (each gate block's 4 steps of 8 values are the 4 streams: a partial dot and a sum of squares a stream, no atomics; the up-mix taking the raw streams and the scales): equal at 1-2 rows, +0.8 / +1.3 ms at 4 / 5 rows (registers).
- HC up-mix with its weights staged in shared memory (16-byte coalesced loads, a lane a weight block): 24 us with bank conflicts, 9.5 conflict-free - the same as `hc_upmix8_k` (9.5-10 us back to back, ~4.7 of it work: DRAM rate for 2.2 MB).
- Routed experts' gate+up at one row with 8 warps a block (half the units each): +0.13 ms a pass.
- The dp4a expert products at one row (`NS_QW4_AIT_MMA=0`): 13.1 against 10.95 ms a pass.

## Ninth round: sampled requests drawn on the GPU

| Change | Measure | Before | After |
|---|---|---|---|
| Verify rows drawn on the GPU (`Sampler::device`, `NS_QW4_DEVICE_SAMPLE`), inkling2's `ns_ink2_sample` | prose ~2.8K tok/s, temp 1.0 / top-p 0.95 | 129-130 (host draws) | 134-136 |
| The draw's row passes over 64 blocks a row (`ns_qw4_sample`) | us a launch, 2-5 rows (picks identical to `ns_ink2_sample`'s on the same logits) | 500-1130 | 57-98 (argmax 57) |
| both | prose ~2.8K tok/s, temp 1.0 / top-p 0.95 ; 0.7 / 0.8 (seed 7, 512 tokens) | 131.4 ; 148.0 | 150.5 ; 155.4 |

- Host draws copy each verify row's 248K logits back (1 MB, ~0.3 ms a row) and scan them; greedy already took the argmax on the GPU (157 tok/s on the same prompt), so a sampled request at temperature 1.0 ran 16% under greedy. Now 4%: the rest is fewer drafts accepted (~72% at temperature 1.0).
- `ns_ink2_sample` was one block of 1024 threads a row through five full-row passes and a 32-step bit search of block reductions: 500 us at 1-4 rows, 1.1 ms whenever one row was flat (the 256th largest under its windows). `ns_qw4_sample`: the blocks' maxima; each value's distance under the row's largest binned into 69 windows (halves to 32, then 40, 48, 64, 90, all) by arithmetic, a shared histogram a block; the narrowest window holding 256 (typically 260-330 values, at most 8192) listed with atomics; one block a row radix-selects the 256th key over the list in shared memory, sorts, and a warp draws (running sums by scan). The fixed sqrt-2 windows of `sample_k` left the flat rows 15K-200K wide (their counts jump from hundreds to most of the row between 16 and 22.6 under the largest) - the half-unit windows were the fix.
- Two serial loops cost more than the passes: one thread summing 64 blocks x 69 windows (27 -> 12 us in the list kernel, ~13 in the tail) and every thread reading 64 block maxima in turn.
