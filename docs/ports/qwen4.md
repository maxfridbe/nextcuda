# Qwen4-35B-A3B on nextcuda

Qwen's first Qwen4 (Qwen/Qwen4-35B-A3B, 2026-12, Apache-2.0): transformers' `qwen4_moe`, the Qwen4-Exp architecture
(llama.cpp and Basalt call it `qwen4exp`). One engine, `llm/qwen4`, two weight formats:

- kaushikvira's Basalt pack of RadixArk's NVFP4 checkpoint (`kaushikvira/Qwen4-35B-A3B-nvfp4-basalt`, one 45 GB
  `.basalt` file), card `qwen4-35b-a3b-nvfp4`, on the RTX 5070 of brainiac-nvidia with host memory;
- unsloth's UD-IQ4_XS GGUF (`unsloth/Qwen4-35B-A3B-GGUF`, 20.5 GB + an 11.5 GB engram part), card `qwen4-35b-a3b-iq4xs`,
  on the RTX 3060 with host memory and the CPU (and an RTX 3080 16 GB later: the plan follows the card's free memory).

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
VRAM; before the fused launches):

| slots | host share | decode |
|---|---|---|
| fixed by the pack's profile (`NS_QW4_ADAPT=0`) | 53.9% | 20.6 tok/s |
| following decode, from the pack's profile | 17.3% (falling through the run) | 42.5 tok/s |
| every expert in host memory (`NS_QW4_EXPERTS_VRAM=0`) | 100% | 22.4 tok/s |

A mixed 2,090-token run (code, maths, three languages, JSON, prose) ended at 21.4% host reads and 42.5 tok/s. Its
profile is `expert-profile.qw4` on brainiac.

**Host reads: in place, copied, or on the CPU?** On the 5070's PCIe 4.0 x16 link the GPU reads host experts in place
(~15 GB/s); DMA copies into VRAM are what the slot cache and the prompt staging use. The CPU path (built for the
3060's x1 link, below) measured slower for decode on this link with the GGUF (46 vs 66 tok/s). A 3060 + 5070 split
would hold every expert in the two cards' VRAM (16.9 GiB of experts + 2.3 GiB dense < 23 GiB), but it was not wanted
here: the 3060 serves other models.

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

## The GGUF (unsloth's UD-IQ4_XS) and the RTX 3060

The same forward pass. llama.cpp's converter writes the products that read one input as one weight (`attn_qkv_gate`:
qkv then z; `ssm_beta_alpha`; `hc_*_down_inject`: the gate's 256 rank rows then the 4 injection rows); the engine reads
them as row views (`resolve`). The MTP block is the last block (`nextn_predict_layers`) and is left out. The norms, A
and the value-head order are stored as in the pack (checked value by value). Each expert's three matrices (IQ4_XS gate
and up, Q4_K down) are copied into one blob at load, so the VRAM cache, the tables and the profile work as for the pack.
The GPU's expert products are nemotronh's `mmvq_ptrs` (Q8_1 rows, an address an entry). A prompt pass groups by expert:
an expert with 8 rows or more is expanded to half once and its rows go through cuBLAS (5070: a 2,900-token prompt
109 -> 378 tok/s). The engram part (`per_layer_token_embd`, IQ4_NL [160M][128], 11.52 GB) is read from the file like the
pack's Q8_0 table. The GGUF's part 2 is that table alone (its header: one tensor), the same 11.52 GB as the repository's
`engram/...-IQ4_NL.gguf_file`.

**The 3060 sits on a PCIe x1 slot.** Reading host memory in place there runs at ~1.6 GB/s (measured at load with a
32 MiB copy): 5.3 tok/s decode, 4.3 tok/s prompts. So on a link under 4 GB/s the experts without a VRAM slot are
computed on the CPU (`cpu.rs`). An expert's device table entry is then a blob of zeros, so the GPU's products give 0 for
it and decode stays sync-free on the GPU side. Per layer, the host reads the routing and the mixed rows (one sync),
queues the GPU's experts, computes its share meanwhile and uploads each token's weighted sum (8 KB). The CPU's products
are int8 dots, AVX2: IQ4_XS nibbles through a `pshufb` table, Q4_K nibbles straight into `maddubs`, the input quantized
per 32 values, eight threads. They agree with the GPU's to 1e-3 relative per expert (`NS_QW4_CPU_CHECK`). Swaps into
VRAM cost ~1 ms each over x1, so the cache adapts less there (4 experts per 16 passes).

| run (3060, UD-IQ4_XS) | prompt | decode | experts on the CPU |
|---|---|---|---|
| GPU reading host memory over x1 | 4.3 tok/s | 5.3 tok/s | (48% read over PCIe) |
| CPU path, the natural-order profile, timing syncs on | 61 tok/s | 30.9 tok/s | 48.8% |
| CPU path, the learned profile, a 38-token prompt + 256 | 74 tok/s | **36.2 tok/s** | 30.2% |
| a 2,900-token prompt + 64 | **195 tok/s** | 32.8 tok/s | |
| an 8,000-token prompt + 64 | 142 tok/s | 32.0 tok/s | |
| a 16,000-token prompt + 64 | 195 tok/s | 25.6 tok/s | |
| through the front door (`llm.chat`), 43 / 358 tokens | | 37.5 tok/s | |

Memory serving on the 3060: 11.4 GiB VRAM (dense 1.97 GiB and ~5,200 experts at 4K, ~4,700 at 32K), 19 GB host. The
GGUF's own perplexity on the 2,900-token doc is 4.04 on the 5070, against 4.22 for the NVFP4 pack's reference; it is
another quantization, so this is a sanity check, not a parity check.

**Decode on the 3060, 2026-12-06** (`nextcuda llm generate`, a 39-token prompt + 256, the learned profile, 18-20% of
the experts on the CPU; nsys first: per token 16 ms of kernels and 10 ms of the GPU idle, ~107 copies back and ~137
stream syncs):

| step | decode |
|---|---|
| before | 42.7 tok/s |
| a layer's routing and rows copied into pinned memory behind a ticket, the shared expert and the GPU's experts queued after it; the host waits for that copy alone; the CPU's sums left in pinned memory for the finish to read (no upload, no sync) | |
| the CPU's pool armed while the host waits (its threads spin for the layer's jobs: a wake-up in this VM costs tens of microseconds), half the CPU's threads (8: 35-39 tok/s, the host thread starved) | 49.5 |
| Q8_0 decode rows read 8 values a lane, not a block of 32 (a warp's loads 34 bytes apart touched 17 x the L1 sectors) | **48-53** |

| the n-gram rows read on 16 threads at once from the pass's start (a token's 16 rows mostly miss the page cache, ~0.2 ms a read, read one after another before), the token rows copied up from the pinned table instead of read in place over x1, no blocking uploads | **55.9** (cold cache, 4 prompts; 49.2 before) |

Tried and not kept: the head's Q6_K rows read two bytes at a time (no change: 340 vs 351 ms for 128 tokens). Not
done, measured first: CUDA graphs. With nsys, a token is ~13.7 ms of kernels and ~11.5 ms idle, but the idle is 64 gaps
of ~130 us at the layers' waits for the CPU's experts, not launches (a kernel is ~8.6 us, a launch ~2 us: the host stays
ahead between waits), so graphs would give well under 1 ms. The MTP drafter is in the GGUF (block 40, Q5_K experts the
CPU path does not take yet); verifying needs a rollback of the DeltaNet state, not done.

The CPU's experts alone (`cpu_experts_clock`, one decode row): 96 -> 50 us for one expert, 109 -> 71 for two. The
pinned path and the pool give the same logits as before, bit for bit (512 tokens through the decode path,
`NS_QW4_ROWS=1`, the profile fixed: KL 0). The Q8_0 kernel sums in another order: KL 0.030 against the old build, top-1
91.8%, perplexity 9.55 (old 9.69) - the same as the port's own reordering, `NS_QW4_FUSE=0` against fusion (KL 0.027,
92.2%, 9.47): one expert routed otherwise moves the rest.

**The RTX 3080 (16 GB), by calculation.** Nothing is sized by name: experts take what `free_or_guess` leaves after the
dense weights (2.0 GiB), the arena (0.4), the reserve (0.6) and the session (0.9 GiB at 32K). On 16 GB that is ~11.6
GiB, ~6,800 experts (66%, against the 3060's ~46% at 32K). From the 3060's timing (12 ms a token on the CPU, ~16 ms on
the GPU at 360 GB/s), the CPU share halves and the GPU part scales with the 3080's 760 GB/s: about 14 ms a token,
~70 tok/s. On a fast slot the link probe takes the GPU-reads-host path instead; the 5070 decodes this GGUF at 66 tok/s
that way.

**Reading host memory over PCIe or computing on the CPU** (the 5070, PCIe 4.0 x16, UD-IQ4_XS, `NS_QW4_HOST_EXPERTS`):

| cold experts | decode (256 tokens) | prompt (2,900 tokens) |
|---|---|---|
| read in place by the GPU (15 GB/s) | **66.4 tok/s** | 109 tok/s before grouping, 378 after |
| computed on the CPU | 46.4 tok/s | 222 tok/s |

On x16 the GPU reading in place decodes faster, and it is the default there; on x1 only the CPU is usable. (The NVFP4
pack has no CPU path: the 5070 does not need one.)

## Speed (brainiac-nvidia)

RTX 5070, PCIe 4.0 x16, `nextcuda llm generate`, greedy, the learned expert profile:

| run | NVFP4 pack: prompt | decode | UD-IQ4_XS: prompt | decode |
|---|---|---|---|---|
| a 38-token prompt, 256 tokens | 80 tok/s | **52.7 tok/s** | 72 tok/s | **66.4 tok/s** |
| a 2,900-token prompt, 64-128 tokens | 480 tok/s | 40.3 tok/s | 378 tok/s | 52.1 tok/s |
| an 8,000-token prompt (16.5K session), 64 | 411 tok/s | 40.7 tok/s | | |
| a 16,000-token prompt (16.5K session), 64 | 446 tok/s | 42.9 tok/s | | |
| through the front door, 44 / 149 tokens (before fusion) | | 41.2 tok/s | | |

The decode steps, in order of what they gave (each behind a switch, each checked against the reference):

| step | NVFP4 decode |
|---|---|
| static profile (Basalt's) | 20.6 tok/s |
| VRAM slots following decode (`NS_QW4_ADAPT`) | 33.9 |
| a block a row for the short, wide hyper-connection matrices; the head through it | 42.5 |
| staged 16-byte loads in the expert kernels (host reads 11 -> 15 GB/s) | (all-host 17 -> 22) |
| fused one-row launches (`NS_QW4_FUSE`): hyper-connection read 7 -> 3, DeltaNet 14 -> 8, shared gate/up; ~540 fewer a token | **52.7** (KL to the reference unchanged) |

nextsycl's notes for the same model (their B70: 75 tg) were read for this. Their biggest win, the router a warp a row,
was already so here. Experts choosing on the card (no read-back in decode) was already so. Fusion paid as they said.
Not done yet: CUDA graphs, a tensor-core grouped expert kernel for the NVFP4 prompt path (the GGUF's half-GEMM grouping
is the first step), the tiled indexer (the indexer is not the cost below 32K), MTP.

**The NVFP4 pack on the 5070, 2026-12-06.** Its expert values and scales from a block's table in shared memory instead
of branches and `ldexpf` per value: the same logits (KL 0 over 512 tokens), expert time 1365 -> 910 ms for 128 tokens,
decode 55-56 -> **68-70 tok/s** (cold cache, 256 tokens). What bounds it now is reading host memory: a build whose expert
kernels read their rows and skip the arithmetic took 1628 ms against the real kernel's 1866 ms (adaptation off, 41-49%
of the experts read from host memory, ~26 GB/s, the link's rate). With adaptation on (~19% from host) the link alone is
~590 of the 910 ms, so an int8 NVFP4 kernel would win little; fewer host reads (VRAM room, the profile) would.

**Tried and not kept (2026-12-06), from Basalt (jesdga95/basalt):**
- *Predicting the next layer's experts and copying them into VRAM beside the work* (the 5070, a fast link). At layer
  l, layer l + 1's router on layer l's MoE input: its top 8 hold 63% of the experts layer l + 1 routes to. The
  predicted ones in host memory were copied into staging slots by a kernel on a side stream and read there by the next
  layer. Slower on both ports (the pack 62-74 -> 47-56 tok/s, the GGUF 81-84 -> 72): the copies did not overlap - the
  next layer waited for them (fewer copy blocks made it worse: 1 a blob 47.6, 2 53.4, 4 56.3), and 37% of them were
  wasted reads of the link. A copy-engine version needs the predicted ids on the host, a sync a layer.
- *The learned expert profile* was kept: Basalt's `data/profiles/qwen4exp-40x256.prof`, learned on a 16 GB card, is
  now both ports' starting profile (host reads 10.7 -> 7.9% on the pack, 24.4 -> 21.3% and 15.4 -> 12.7% on the GGUF).

Where a decode token's time goes (NVFP4, before fusion, `NS_QW4_TIME=1`): experts 43% (the host reads), hyper-connection
reads 16%, DeltaNet 14%, shared expert 8%, head 5%, QSA 4%. The GGUF decodes faster than the pack (66 vs 53) mostly
because nemotronh's int8 expert products beat this engine's float NVFP4 kernel; an int8 NVFP4 kernel is the next step
for the pack.

**What did not pay:** staging the NVFP4 prompt pass's host experts by DMA (+11% only: the prompt path is bound by the
expert kernels' arithmetic, ~0.8 TFLOP/s on CUDA cores); a spinning thread pool for the CPU's experts (the 8-vCPU VM's
host thread lost its core: prompts 195 -> 130 tok/s, decode unchanged); the int8 tiles for the prompt's dense products
(+6% perplexity at 3K).

## Not done

- The RTX 3080 itself: its numbers above are a calculation from the 3060's.
- A tensor-core prompt path for the NVFP4 experts; an int8 NVFP4 decode kernel; CUDA graphs for decode (~800
  launches a token after fusion). The CPU path's types beyond IQ4_XS / Q4_K (other unsloth quants: Q5_K, Q6_K experts).
- The DFlash 2 drafter (unsloth's `MTP/dflash-*.gguf`). (The MTP drafter and the vision tower: below.)
- Contexts beyond the card's 32K: the indexer path is checked to 3K tokens. Its selection is a search per row over
  all complete groups (fine at 32K: 8,192 groups); KV is half (26 KiB a token).

## Drafting with the GGUF's MTP layer (2026-12-07)

The GGUF's last block (`blk.40`, `nextn_predict_layers`) is the MTP layer: the target's four final streams, one RMS norm
over all of them (`nextn.hnorm`), through the hidden half of `eh_proj` per stream, plus the next token's row
(`nextn.enorm`) through the embedding half added to every stream; then a QSA layer with its own cache, its 256 Q5_K
experts (all in VRAM, 0.52 GiB) and a shared expert, and the head through its own mix (`nextn.hc_head_*`). llama.cpp's
`eh_proj` is [embedding | hidden] (swapped, `NS_QW4_MTP_SWAP=1`: 0 of 127 drafts accepted). The layer runs behind every
pass (its cache over the pass's rows); a step drafts `NS_QW4_DRAFTS` tokens (default 1) chained on its own streams,
verifies [token, drafts] in one pass and keeps what the sampled tokens match. A rejected row is cut back: each DeltaNet's
state and convolution rows from the scan's snapshots, the n-gram convolution's state remade from the one before the
pass and the kept rows; the caches' later positions are written again. Exact: on the 5070 with the same products for
one and two rows (`NS_QW4_FUSE=0`, `NS_QW4_ADAPT=0`) the drafted and plain greedy texts are the same 256 tokens through
25 rollbacks. With the default launches they part where the products differ (below).

What a pass of n rows costs (score.txt teacher-forced in passes of n, warm):

| card, weights | 1 row | 2 rows | 3 rows |
|---|---|---|---|
| 5070, GGUF | 14.4 ms | 23.3 ms (1.6x) | 37.1 ms (2.6x) |
| 5070, NVFP4 pack | 16.6 ms | 27.5 ms (1.66x) | 39.8 ms (2.4x) |
| 3060, GGUF | 25.5 ms | 32.1 ms (1.26x) | 57.9 ms (2.3x) |

Decode, 256 tokens, n-gram table cold, ~80% of drafts accepted:

| card | prompt | no drafts | 1 draft | 2 drafts |
|---|---|---|---|---|
| 3060 | explanation | 55.6 | **63.5** | 47.1 |
| 3060 | Python code | 42.1 | **48.1** | 45.7 |
| 3060 | short story | 56.0 | **62.0** | 50.5 |
| 5070 | explanation | 87.2 | **95.3** | |
| 5070 | short story | 89.3 | **98.3** | |
| 5070 | Python code | 74.8 | 69.8 | |

The NVFP4 pack has no MTP block in this form (Basalt's `mtp/*` sections, Q2_0 experts): not drafted.

**The GGUF's paths differ by more than the pack's.** Teacher-forced, 128 tokens of high-entropy text: the fused
one-row launches, the unfused small-pass products, the prompt path and `NS_QW4_EXACT` each differ from one another by a
mean KL of ~0.05-0.07 (median ~0.016, a few near-tie rows carrying half), while on the pack one row, two rows, fused and
unfused are identical (KL 0) and the prompt path is 0.0099 off. No uninitialized reads (compute-sanitizer initcheck);
no drift along the text. The GGUF's expert products round their inputs to Q8_1 (in every mode), which turns a 1e-6
difference in summation order into whole rounding steps; the pack's take float inputs. So a verify pass gives the GGUF
slightly different greedy text than plain decoding, as any change of batch would.


## Pictures (2026-12-09)

unsloth's `mmproj-F16.gguf` beside the model (899,283,200 bytes; `clip.projector_type qwen3vl_merger`): Qwen3-VL's tower,
the one `crates/qwen35/src/vision.rs` runs for Qwen3.8 - 27 blocks of 1,152, no deepstack mergers - its merger out to
2,048. `llm/qwen4/src/vision.rs` is this engine's copy of it, changed for a card the experts fill:

- **The weights never stay on the card.** They are read from the file on the first picture (half matrices, float32
  vectors: 0.84 GiB of host memory), kept while pictures come (`NS_QW4_VISION_IDLE_S`, 300 s; a watcher thread drops
  them), and each picture uploads them a block at a time into the engine's arena beside its activations (the patch
  embedding and the merger for the whole picture, one block's 30 MB at a time). The arena (429 MiB) bounds a picture:
  larger ones are scaled down until their work fits (~2,900 cells). No expert slot is given up.
- **In the prompt** (serve's `<|vision_start|><|image_pad|><|vision_end|>`, the pad replaced by the picture's cells,
  `PICTURE_TOKEN | key | i`): a cell's row is the tower's (`token_rows` writes each run over the table's rows); the n-gram
  hashes and the history take a cell as `ple.image_token_id` (248056); the MTP layer reads the same rows.
- **M-RoPE** (`rope.dimension_sections [11, 11, 10, 0]`, interleaved): a session keeps its pictures' spans (start, cols,
  rows). A cell's position is (base, base + row, base + col), the text after a picture goes on from base + max(cols,
  rows); qwen35's `ns_q35_qk_norm_mrope` rotates q and k and the indexer's q, and the indexer's pooled keys turn at their
  group's first cell's position (`ns_qw4_idx_compress_pos`, new). A session without pictures takes the old kernels:
  text-only runs are unchanged. Spans are in checkpoints (`NSQWEN42`; one without pictures keeps the `NSQWEN41` form, so
  the disk cache stays valid), cut back by a rollback, cleared by a reset.

Answers (greedy, thinking off, 1 draft): both cards read the test pictures right - the bar chart's four values and its
title, the harbour notice's berths (4 to 7), dates (23 March - 3 April 2026), VHF channel (12) and contact, a detailed
and correct description of a generated album cover (a violin on fire over a neon grid).

| picture (cells) | 3060, GGUF: tower | prompt read | tg | 5070, NVFP4 pack: tower | prompt read | tg |
|---|---|---|---|---|---|---|
| chart 1024 x 640 (640) | 2.04 s (the weights read) | 677 tokens, 6.5 s | 56.7 | 1.03 s (the weights read) | 677 tokens, 1.8 s | 59.2 |
| page 1088 x 1408 (1,496) | 2.41 s | 1,546 tokens, 14.2 s | 55.7 | 0.81 s | 1,546 tokens, 3.2 s | 60.9 |
| cover 1024 x 1024 (1,024) | 1.65 s | 1,055 tokens, 12.2 s | 47.7 | 0.47 s | 1,055 tokens, 2.4 s | 65.5 |

(The tower's time includes the upload of its 0.84 GiB: ~0.5 s over the 3060's x1 link, ~0.03 s on the 5070. The prompt
column includes the tower.) Host memory serving with a picture: the box kept >= 8.6 GiB available.

## Qwen's MTP update (2026-12-07), and the drafter for the NVFP4 pack (2026-12-09)

Qwen updated the MTP layer ("to improve generation speed; main weights unchanged"). unsloth's `MTP/graft_mtp.py` patched
our UD-IQ4_XS shard 1 in place (0.59 GB of `blk.40` downloaded, sha256 checked before and after: now
`9ac1d6d2...`, the card's revision 252c8a4e). The NVFP4 pack has no MTP layer of its own: the engine now takes one from a
file beside the model (`NS_QW4_MTP_FILE`, else `mtp-*.gguf`), unsloth's standalone `mtp-Qwen4-35B-A3B-Q5_K.gguf` - the same
30 tensors as the GGUF's built-in layer, Q5_K experts - its `blk.40` read beside the pack's tensors. The memory plan now
counts drafting's own room a session (the DeltaNet snapshots a draft, the MTP layer's cache): three drafts with two
sessions ran out of VRAM before.

Speed (`nextcuda llm serve`, one session, 32K, greedy, thinking off, 256 tokens, a warm-up request first; tg, drafts
accepted / made; one run a cell, +-4% is noise):

| card, weights | prompt | no drafts | old, 1 | old, 2 | new, 1 | new, 2 | new, 3 |
|---|---|---|---|---|---|---|---|
| 3060, GGUF | explanation | 47.4 | 50.0 (116/139) | 46.5 (149/199) | 48.5 (113/142) | 47.3 (150/188) | 42.4 (164/223) |
| 3060, GGUF | Python code | 53.1 | 62.7 (125/130) | 58.0 (152/193) | 59.2 (117/139) | **63.0** (158/184) | 58.5 (175/212) |
| 3060, GGUF | short story | 48.0 | 43.9 (95/160) | 38.8 (121/220) | 44.1 (93/162) | 36.4 (115/215) | 29.2 (119/247) |
| 5070, GGUF | explanation | 75.3 | 82.7 | 77.5 | **83.8** (113/143) | 78.4 (148/196) | 72.9 (165/219) |
| 5070, GGUF | Python code | 61.2 | 57.8 | 51.4 | 58.8 (123/132) | 55.0 (161/184) | 51.2 (178/207) |
| 5070, GGUF | short story | 67.9 | 70.6 | 64.8 | 69.6 (91/164) | 64.9 (115/218) | 57.3 (123/240) |
| 5070, NVFP4 pack | explanation | 68.1 | | | 69.3 (113/143) | 61.0 (146/197) | 52.2 (161/222) |
| 5070, NVFP4 pack | Python code | 55.7 | | | 54.6 (122/133) | 49.0 (158/185) | 45.6 (179/207) |
| 5070, NVFP4 pack | short story | 62.0 | | | 56.2 (90/165) | 49.9 (117/216) | 42.9 (122/240) |

The new weights' gain is in the later drafts (code, two drafts: 152/193 -> 158/184; three drafts now reach 175/212),
as unsloth's B200 numbers say - but here a verify pass of 2-4 rows costs 1.3-2.6x a one-row pass (the table above), so a
second draft pays only where nearly every draft is taken (the 3060 on code). One draft stays the default; the pack's card
leaves the drafter off (`NS_QW4_DRAFTS: '0'`: it costs 0.5 GiB of expert slots and gave -9 .. +2%). (Three drafts with two
sessions failed to load before the plan counted drafting's room; every row here loaded with it.)

## The NVFP4 pack on the 5070: the FP4 silo and sjk4 (2026-12-10)

The silo (`kernels/llm/qwen4/silo/fp4moe_sm120a.cu`, after Basalt's `moe_fp4.cu`) runs a prompt pass's routed experts on
Blackwell's block-scaled FP4 tensor cores (W4A4) for passes of `NS_QW4_FP4_ROWS` rows or more (512); `NS_SILO=0` turns it
off. Teacher-forced against transformers at 2,900 tokens: KL 0.0089 without it, 0.0205 with it.

The card's preset is sjk4 (llamAmpere's SJ-KVaRN 4/4): 0.62 KiB a token on the card and 5.35 KiB in pinned host memory
past 64K, so the card keeps more experts. A 128K window, `--parallel 1`, tok/s (prompt read / decode):

| prompt tokens | f16 | sjk4 |
|---|---|---|
| 3,135 | 531 / 57.4 | 871 / 75.5 |
| 28,075 | 549 / 59.7 | 971 / 74.4 |
| 58,589 | 527 / 59.0 | 943 / 72.0 |
| 91,375 | 551 / 59.2 | 1,003 / 72.0 |
| 115,142 | 561 / 58.6 | 1,023 / 72.3 |
| experts in VRAM | 2,642 | 4,461 |
| room | 130,533 tokens | 105,113 tokens |

Quality at length: an 83,347-token prompt, then 512 tokens scored, sjk4 against f16's distributions: KL mean 0.017
(max 0.22), the same top token 96.1%, perplexity 3.1673 against 3.1641.

### Prompt reads: the staging, the lent slots, the precise tail (2026-12-10)

A 14K-token prompt on the 5070 (sjk4, the silo on) spent 51% of its time in the routed experts and 13% grouping and
staging them: 37% of the routes went to experts in host memory, read in place over PCIe by every 128-row tile (64 staging
slots took a layer's hottest only). In steps, prompt read / decode tok/s at a 32K window:

| | 14,114 tokens | 24,967 tokens | decode | experts in VRAM |
|---|---|---|---|---|
| 512-row passes, 64 staging slots (before) | 706 | 688 | 75-78 | 4,423 |
| 2,048-row passes, 320 slots (two halves on the copy lane), arena of its own | 2,107 | 2,098 | 68-69 | 3,664 |
| the same in 1,047 lent slots (NS_QW4_LEND) | 2,076 | 2,081 | 75-77 | 4,605 |
| and the last 511 tokens precise (NS_QW4_FP4_TAIL) | 1,933 | 2,046 | 75-76 | 4,605 |

Lending: the slab's coldest slots hold experts during decode; a pass of more than 64 rows (or a picture) evicts them -
their table rows to host memory - and runs its 1.2 GiB arena and the staging there; the next short pass copies them back
on the copy lane (~0.1 s) and the arena of its own (176 MiB, 64 rows) returns. A prompt is then bound by the copies: each
2,048-row pass streams the ~10 GB of a pass's host experts at ~15 GB/s (larger passes: 4,096 rows 2,499 tok/s, 8,192
2,642 with the arenas of their own).

Teacher-forced at 2,900 tokens against transformers: the silo off 0.0077; every pass in FP4 0.036; the last 511 tokens
precise 0.025.

## Against Basalt, its source read again (2026-12-11)

The same token ids (the chat template, thinking off) to both engines on the 5070: a fresh load a run, a 128K context, 128
greedy tokens, one draft a step (ours: the MTP layer; Basalt `--spec 2 --prefill auto`, KV its default fp16). Ours with
16K-row prompt passes (`62bcc67`):

| prompt | ours prompt | Basalt prompt | ours decode | Basalt decode |
|---|---|---|---|---|
| 913 | 606 tok/s | 2,074 | 86 | 101 |
| 6,834 | 1,887 | 5,497 | 83 | 129 |
| 28,495 | 2,391 | 6,158 | 74 | 126 |
| 59,361 | 2,434 | 6,425 | 66 | 127 |
| 115,143 | 2,482 | 7,063 | 71 | 126 |

What differs, most important first. Kernels for these go in the qwen4 silo (`kernels/llm/qwen4/silo`), not the shared
kernel libraries: the shared GEMMs (`ns_hgemm.cu`, the mmq tiles, `nh.cu`) serve every other model.

Prompt (2.5-3.4x behind):
1. **Dense projections.** Basalt reads the pack's `dense` section: int8 rows with one FP32 scale each, multiplied by
   int8 activations on the int8 tensor cores (W8A8), the epilogue writing BF16 rows. We read the `gguf` section's Q6_K
   through the shared mmq tiles (Q8_1 activations). gdn proj alone is 0.66 s of a 24,850-token prompt's 8.2 s.
2. **Hyper-connections.** Basalt keeps the four streams in BF16 (we keep f32: twice the bytes each read and write), reads
   them in one kernel (the RMS scales, the injection logits and the normed rows' int8/FP8 image), does `hc_down` as an
   FP8/int8 GEMM, `up` and the mix fused, and fuses each half's write with the next half's read and with the MoE's
   combine. Ours: norm, down, up, mix, read and write as separate launches, 1.4 s of the 8.2.
3. **Routed experts.** One fused flat NVFP4 path a layer: the rows grouped on the GPU, the tiles planned on the GPU,
   batches of experts a launch, a TMA down product writing BF16. Ours: 2.1 s of the 8.2.
4. **Fixed cost a pass.** At 913 tokens Basalt is 3.4x ahead: it reads the next chunk's n-gram rows on a thread while the
   GPU runs this one (ours start with the pass), and warms its products' kernels for the row counts a prompt reaches.
5. **Passes.** Up to 32K rows for NVFP4 packs (16K before ours' sub-chunks; ours now 16K). Its streaming guesses the next
   layer's experts by running that layer's router on this layer's rows (copy-ahead); ours stages by score.

Decode (126 at depth against ours 66-86):
6. **After a long prompt.** Ours decodes slowly for the first ~100 tokens while the expert cache re-adapts (59K: 66 tok/s
   over 128 tokens, 82 over 256; 92% of routes in VRAM). Basalt refills the lent slots after a prompt and swaps every
   4 rounds; it is at 126 from the first token.
7. **Misses on the CPU.** Basalt computes every miss on the CPU (0.00 experts a layer over PCIe; 3-4 a layer) with
   AVX-VNNI `vpdpbusd` and blocks decoded once for all of a window's tokens. Ours on the CPU = ours over PCIe on this VM
   (79 vs 82 tok/s at 59K); the VM has AVX-512 VNNI.
8. **Short context.** 86 against 101: the per-token kernel count (the decode profile's small launches) as before.
