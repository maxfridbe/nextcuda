# MoE decode speed playbook (what made nextcuda's Qwen4-35B-A3B decode fast)

A hand-off list for an agent working on **another engine or another MoE model**. Each item was measured on
nextcuda (Rust + CUDA, RTX A5000 Laptop 16 GB, Qwen4-35B-A3B "ATX" 3.5 bpw: 40 layers = 30 DeltaNet + 10 sparse
attention, 256 experts / 8 active + a shared expert, hyper-connections, an MTP draft layer), most of it ported from
llamAmpere (a llama.cpp fork tuned for Ampere). Starting point 56 tok/s decode; now ~92 tok/s without speculation and
~140-150 with MTP speculation.

**Ordered by measured impact on this model.** The gain you get depends on your engine: each item says how to check if
it applies before spending time on it. The full story with every number is in `perf-lessons-llamampere.md`. For the
broader cross-engine CUDA static-audit, spill-triage, prompt-tuning, and verification workflow across `sm_86` and
`sm_120`, see `skills/cuda-llm-tuning/SKILL.md`.

## Before you start: measure the right things

Do these first; several items below were only found because of them.

1. **Host time per pass vs GPU time per pass.** Time the host's queuing of one decode pass (wall clock around the
   launch loop) against the GPU's time (events around the pass). If the host is longer, launch and host overhead is
   the problem (items 5, 7, 9). If the GPU is longer, kernel time is (items 2, 3, 4, 8).
2. **Per-part GPU time** with events at part boundaries (embed, attention, DeltaNet/SSM, router, shared expert, routed
   experts, head). Record them *inside* the graph if you use graphs (`cudaEventRecordWithFlags(...,
   cudaEventRecordExternal)`). Use **one label per call site**: a shared helper booking time under its caller's label
   hid a whole layer's worth of time here.
3. **Event timing inflates small kernels** (each event adds a few µs). A fusion that saves a 3 µs launch looks like a
   10 µs win under events and can be worth nothing under graph replay. Confirm every win end to end (tok/s).
4. **For speculation, split the gap into acceptance and cost.** Report per request: tokens, accepted drafts,
   steps (= tokens - accepted), ms per step, rows per step. Two engines with the same acceptance and different tok/s
   have a per-step cost gap; the same ms/step and different tok/s is acceptance.
5. **Compare warm against warm.** A CLI run captures graphs mid-generation; a warm server does not. Run the reference
   engine and yours on byte-identical prompts.
6. **Microbenchmark kernels against the shipped library** (small C++ that dlopens the real `.so` and times one entry
   point at 1/2/4/8 rows). Most kernel findings here came from these, not from end-to-end runs.
7. Check correctness of every kernel change: greedy text identical where the sum order is unchanged, otherwise a
   reference kernel compared numerically (e.g. relative RMS < 1e-2 for int8 paths, < 1e-4 for float).

## 1. Speculative decoding with the model's MTP layer — +50% (92 -> ~140 tok/s)

The single biggest lever, **but only after item 2**: a verify pass of k+1 rows must cost close to one row, or deeper
drafts lose. Before the work below, t=1/2/3/4 passes cost 12.4 / 18.1 / 25.1 / 25.8 ms and only 1 draft paid off.
Pieces, each measured:

- **PIPESTOP** (stop drafting once the drafter's top-1 probability q < 0.88 or prod(0.25 + 0.75 q) < 0.70, keep at
  least 1): 122 -> 128 tok/s (+5%). Needs the argmax kernel to also return the softmax probability of the argmax.
- **Adaptive draft depth** (floor 3, ceiling 4; climb after N consecutive full accepts with N = 2/4/6/5/4/3/2 for depth
  1..7, drop after max(5 x depth, 20) rejected drafts): +1.5-2.5% on every prompt set.
- **Draft head over a frequent-token shortlist** (65,536 of 248,320 rows; low BPE ids are the frequent ones, or
  llamAmpere's curated `flash_next_65536` list) and that shortlist quantized to Q4_0: +3.7% tok/s, draft call -7%,
  acceptance unchanged. Map the shortlist index back to the real token id.
- **Each draft step as one replayed CUDA graph** (position in device memory): draft call -10%.
- **The draft layer's own matrices on the fast kernels** (here its eh_proj was expanded to F32: 55 -> 17 µs at 4 rows
  once kept quantized on the tensor cores). Check that the draft layer's weight types are covered by every fast path.
- Copy-first (verify tokens copied from an earlier repeat of the context instead of drafting): no effect on
  summaries/chat; helps code editing/quoting. Cheap to add.

Check if it applies: the model has an MTP / nextn layer (or you have a draft model), and item 2 is done.

## 2. Make a verify pass of 2-8 rows cost about one row — prerequisite for item 1, +11-20% with speculation

Every decode kernel must take N = 2..8 activation rows per weight read. A T=1 kernel run T times, or a path that only
fuses at one row, makes verify cost grow linearly.

- **Tensor-core matvecs with the rows as the MMA's N columns** (`mma.m16n8k32.s8`: 16 weight rows decoded per fragment,
  up to 8 token rows as N): rows 2-8 nearly free. The dp4a kernel cost 56 / 82 / 157 µs at 1 / 2 / 4 rows; the MMA
  kernel 51 µs at 1-8 rows. With speculation 89.7 -> 108 tok/s.
- **Fused multi-row paths**: the one-row fused products (DeltaNet qkv+z and beta+alpha, shared expert gate+up, the
  hyper-connection mix) extended to 8 rows: 4-row verify 18.9 -> 16.8 ms, 110 -> 122 tok/s (+11%).
- **Kernels that un-interleave fused outputs** in one launch instead of strided copies (3 copies + 2 gate kernels -> 1
  kernel per DeltaNet layer: ~0.15 ms a verify pass).
- **Expert down-projection without split-K** for verify widths (llamAmpere's DGROUP_M4: each warp owns a 16-row slab
  across all of K with a 2-stage cp.async ring, 2 warps a block, no block reduction): 58.9 -> 47.5 µs at 32 routes,
  routed-expert time -8.5% at ~2.6 rows. At one row keep split-K (more blocks win there).

Check if it applies: time one pass at t = 1, 2, 4, 8. If t=4 costs much more than ~1.3x t=1, look per part for the
one that scales.

## 3. Decode matvecs on the int8 tensor cores, activations prepared in fragment byte order — +8-13% each

llamAmpere decodes each 16-row weight slab straight into MMA A fragments, and its activation prep writes int8 in the
MMA's B **fragment byte order**, so a lane's activations arrive as one 16-byte load per 64 columns.

- dense AI65NL (attention, shared expert, head): 78.6 -> 88.5 tok/s no-spec (+12.6%), 95.1 -> 108.1 with spec
- dense AIT5 (DeltaNet projections): 72.4 -> 78.6 (+8.5%)
- routed experts (gate+up+SwiGLU fused, grouped so one block leads up to 8 routes of the same expert): +8%

Check if it applies: your decode matvec is dp4a or float and the weight format is block-quantized with a per-fragment
decodable layout. Biggest win when speculation is on (see item 2). On Intel Xe: DPAS / `joint_matrix` int8.

## 4. Flash-decoding split for attention whose grid is (rows x heads) — +39% at 10K context

With few KV heads (GQA/MLA, 2-8), a decode attention kernel launching `rows x KV heads` blocks runs on 2 SMs of 48.
Here sparse attention took 717 µs a layer at 10K context against ~15 µs of memory traffic. Split the keys 32 ways
(each block keeps its own max and sum, a small combine kernel joins them): 46.3 -> 64.6 tok/s at 10K.

Follow-ups that also paid (kernel time -10..25%, ~+1.5% end to end): query slices in registers rather than shared
memory (each lane reading 8 consecutive floats was an 8-way bank conflict per key), the per-head shuffle reductions
interleaved instead of run back to back, value loads 8 keys at a time; the scratch allocated at load (a scratch first
needed inside a graph capture cannot be allocated there, and the guard silently fell back to the slow kernel).

Check if it applies: decode tok/s drops as context grows while the reference engine's stays flat; count the blocks
your decode attention launches.

## 5. Replay one CUDA graph unchanged, don't re-capture each pass — +6% (and a leak to avoid)

Re-capturing every pass costs 1.3-2.7 ms of host time the GPU waits through. Replaying needs every per-pass value out
of kernel arguments: the position in a device `int64` written by a one-thread kernel before the pass; grids and scratch
sized for a context bucket; conditional launches always launched and deciding on the device. 74.8 -> 79.5 tok/s
no-spec, 85.8 -> 89.7 with spec. Build a **graph fingerprint debug tool** first (every captured node's function, grid,
shared memory and argument bytes, diffed against the previous capture of the same key): it lists exactly what changes.

**Bound the graph cache.** Keyed by (rows, session buffers, context bucket), a server's graphs grew until
`cudaGraphInstantiate` ran out of memory (HTTP 500 after a few requests). Key without the bucket, re-capture into the
same exec with `cudaGraphExecUpdate` when the bucket changes, cap the count (16 here).

Check if it applies: host time per pass is a large share of the pass (see "Before you start" 1). In ggml-style engines
graphs were worth +25%; in an engine that already launches lean, re-capture alone was only +2.7%.

## 6. Put every fast path's format check in sync with your weight formats — +7.6%

The fused one-row paths existed but only ran for the formats one helper accepted. A new quantization format silently
fell back to the unfused path (twice the launches, the input quantized again per product). **When adding a weight
format, add it to every fast path's support predicate, and log at load which path each layer takes.**

Check if it applies: grep for the fast paths' type predicates; compare against the types in the model file.

## 7. Greedy argmax on the GPU — +7%

Read back 4 bytes per row instead of the whole logits vector (1 MB here) and a host scan: ~66 -> 70.8 tok/s. With
speculation, return the top-1 probability too (PIPESTOP needs it); a two-stage argmax (64 blocks, then 1) beat one block.

Check if it applies: any engine copying logits to the host for greedy decoding.

## 8. A second work stream for independent work inside the graph — +4.4% no-spec, +3.1% with spec

Run the shared expert on an aux stream beside the routed experts (fork by event before it, join by event before the
combine). Inside a capture the aux stream joins via the event, so the graph gets two parallel branches; both are small
grids at a few rows, so they overlap well. 88.9 -> 92.7 tok/s, output identical. Same idea, not yet tried here:
the attention indexer beside the q/k/v projections, DeltaNet's gate projection beside qkv.

Check if it applies: MoE with a shared expert (or any two independent small kernels per layer) in a serial stream.

## 9. Keep the expert cache's upkeep off the critical path — +4%

The routine deciding which host-resident experts to promote into VRAM sorted every slot every pass, even with nothing
to promote: 0.3-0.4 ms of host time per pass while the GPU waited. Early-return when nothing is hot, partial-sort only
as many cold slots as you will swap, issue the copies async and order them by event: 88.5 -> 92.0. Keep swapping itself
(no swaps 115 tok/s, swaps 128 with spec). Better still: all experts resident (budget the card for experts first,
the KV cache second; +3% here) or a device-side lookup (llamAmpere's ONEGRAPH).

Check if it applies: any experts in host memory; host time between passes.

## 10. Radix select for top-k in sparse attention's indexer — +3.5% at 2.8K context

32 bisection steps (each a block reduction over every candidate) replaced by 4 passes of a 256-bin histogram, then a
ballot prefix sum for the in-order output. Identical selection; no-spec at 2.8K context 84.8 -> 87.8 tok/s.

Check if it applies: models with a learned top-k indexer (DeepSeek-V3.2-style sparse attention, QSA, NSA).

## Smaller wins

- Column-blocked short matvecs (2 output rows per block) for wide, short matrices bound by re-reading the activations
  from L2 (8192 -> 260): 24 -> 21 µs. Int8 activations did not help there; fewer blocks reading x did.
- Async expert copies with their table updates staged and copied after the last ticket.

## Tried and not worth it here (save yourself the time)

- **One attention kernel for all verify rows over the union of their selected keys**: 2x slower. Its cost was the
  per-(row, head) score reductions, and its 64 blocks starved the GPU. Reading keys once was not the bottleneck.
- **Folding the hyper-connection RMSNorm into the following matvec** (sums of squares in the same read): no change
  under graph replay, and the per-stream accumulators spilled registers at T > 1.
- **More attention splits (64, 128 instead of 32)**, **bigger context buckets (1024, 4096)**, **split-K matvec**,
  **Q8_1 + dp4a for the HC gate**: no change or slower.
- **Copy-first speculation on summaries/chat**: no effect (it needs verbatim repeats of 8+ tokens).

## Not yet done (where the remaining gap to llamAmpere is)

- Recurrent (DeltaNet/SSM) rollback by moving an index into a ring of per-row states instead of copying a snapshot
  back (llamAmpere's `rs_idx`): ~0.15-0.25 ms a step with speculation.
- A 4-bit KV cache for sparse attention (llamAmpere's SJ-KVaRN 4/4) and more aux-stream branches.
- Single-row decode is still ~5% behind llamAmpere at long context; the routed experts reach ~280 GB/s (gate+up) of
  448 peak.
