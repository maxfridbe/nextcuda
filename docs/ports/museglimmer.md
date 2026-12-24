# Muse Glimmer 1.5 30B on nextcuda (`llm/museglimmer`)

Meta's dense Muse Glimmer 1.5 (llama.cpp's `muse-glimmer`, src/models/muse-glimmer.cpp) with its DFlash2 drafter
(llama.cpp's `dflash`, src/models/dflash.cpp and dflash2.cpp, plus the greedy lattice walk in common/speculative.cpp).
One card holds both: unsloth's UD-IQ3_XXS (13.1 GB) and `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (1.9 GB), about 70K
tokens of context beside them. Card: model-cards/llm/muse-glimmer-1.5-30b-iq3xxs-16g.yml (not installed).

Phase A of the port (2026-12-24, branch muse-port): plain decode and prompt passes matched against llama.cpp, the
drafter's chain exact, the speed table below. Phases B-D (same day): a tree of up to 32 drafts verified in one pass,
with acceptance that keeps the text exactly the undrafted text, the context's echoes in the tree, and Sneo's fitted
tree planner; see "The tree" at the end.

## The model

- 52 layers of 6,656, SwiGLU 19,968, 32 query / 2 key heads of 128, vocabulary 202,048, RMS eps 1e-5.
- Layers 0, 1, 2 of every four attend over a window of 2,048 with rotary positions (NORM: adjacent pairs, base
  500,000, angle p * base^(-2i/128) as llama.cpp takes it). Every fourth layer attends over everything, without positions.
- The token rows are RMS-normed with no weight. Each layer runs:
  - attention: RMS norm, q / k / v, per-head q and k norms, rotation on the windowed layers, attention at 1/sqrt(128);
  - a gate: sigmoid(W_gate . the normed rows) times the attention, then the output projection;
  - its own RMS norm (eps 1e-8, a weight) before the residual add;
  - the MLP: RMS norm, SwiGLU, its own post norm, add.
- The head: the last norm, the head, logits x 0.19612, then 20 tanh(x / 20).

## The engine

- `kernels/llm/museglimmer/mg.cu`: the per-head norms with the rotation, the gate, the post norm into the residual,
  the plain norm, the soft cap, and a candidate gather for the selector.
- The attention runs over a ring (the windowed layers: 2,048 plus a pass's slots) or over the whole context.
  - Its keys split at fixed absolute positions (multiples of 512) for passes of up to 32 rows, so a row's result does not
    depend on the rows beside it.
  - Rows may see the pass's own keys through a bit mask, at positions of their own: the tree's hook.
- The products are the shared ones:
  - qwen35's tile products on the int8 tensor cores;
  - nemotronh's `ns_nh_mmvq_one` for decode rows when no drafter is loaded, and for Q5_K, which the tiles lack;
  - ergo's ring store.
- The token table lives in mapped host memory (NS_MG_EMBED_HOST, default on), which frees 0.76 GB for context.
- The drafter (`draft.rs`):
  - Taps the residual going into layers 2, 14, 26, 38 and 50.
  - fc and the encoder norm turn those rows into each drafter layer's keys and values, stored in its own window ring
    with NeoX rotation. A decode step's rows wait until the rollback says which stay.
  - A draft is one pass of [last token, mask x 15] at the next positions over that context and the block's own rows.
    The attention is not causal, and DFlash2's dynamic depthwise convolution runs around attention and MLP.
  - The drafter's norm and the target's head then give each row's 16 best candidates. The selector's walk takes
    logit + successor[c] . (predecessor[prev] * gate(h)), as llama.cpp does. The codebooks stay in host memory.

## Parity with llama.cpp (a10292098; `reference/museglimmer`)

The prompt is a 31-token chat ("Write a short poem about a lighthouse keeper...", reasoning strength 8). The run is
mg-ref.cpp on the CPU, with each layer's tensors dumped, then `nextcuda llm check`:

| tensor | nextcuda vs llama.cpp CPU | nextcuda vs llama.cpp CUDA | llama.cpp CUDA vs its CPU |
|---|---|---|---|
| embd_norm | 1.000000 | 1.000000 | 1.000000 |
| l_out-0 | 0.999953 | 0.999967 | 0.999941 |
| l_out-10 | 0.999896 | 0.999934 | 0.999885 |
| l_out-20 | 0.999789 | 0.999857 | 0.999765 |
| l_out-30 | 0.999609 | 0.999759 | 0.999610 |
| l_out-40 | 0.999205 | 0.999046 | 0.999090 |
| l_out-51 | 0.996186 | 0.996582 | 0.995676 |

- Within each layer every step is ≥ 0.9999 against its own input. The first layer's q / k products are 0.999987
  (activations quantized to 8 bits a different way from the CPU's).
- The drift that builds up over the 52 layers matches llama.cpp's own CUDA build against its CPU build.
- The next token is the same (" to", logit 19.458 on both). The last token alone after the rest reaches cosine 0.99997
  against the whole prompt at once.
- Greedy, 64 tokens:
  - nextcuda against llama.cpp CUDA: all 64 equal.
  - Against llama.cpp CPU: the first 31 equal. Token 32 is a near tie in the reference (a 0.0125-logit gap), and
    llama.cpp CUDA leaves the CPU's text at the same place, in the same way.
  - Teacher-forced on the CPU reference's 64 tokens, the top token equals llama.cpp's at 62 of 64. The two that differ
    are the reference's two smallest gaps (0.0125, 0.031). Both product modes give these numbers.

## The drafter: exact

- The default with the drafter is NS_MG_TILES_FROM=1: every product takes the tile kernels, whose row results do not
  depend on how many rows share the pass. A verify row is therefore its one-row pass bit for bit.
- Greedy drafted text equals the same engine's undrafted text byte for byte:
  - code and prose at temperature 0, 256 tokens, with 7 and with 15 drafts;
  - the 64-token poem prompt.
  The comparison is `--ids-out`, then cmp.
- Sampled requests draw each row from its own logits and keep the drafts while the draw equals them. That is the same
  distribution as one pass at a time.
- Acceptance agrees with llama.cpp's own DFlash2 on the same prompts (256 tokens, temperature 0, 15 drafts a step):
  - code: llama.cpp 188 kept of 981, nextcuda 191 of 1,005;
  - prose: llama.cpp 154 of 1,444, nextcuda 153 of 1,545.
- Without a drafter (NS_MG_DRAFT=none or `--no-mtp`) decode takes the faster one-column products. The text can then
  differ from the drafted text at near ties: both are valid greedy decodes of the model, as llama.cpp's batch sizes are.

## Speed (RTX A5000 laptop card, 16 GB; 256 tokens, `--ignore-eos`, reasoning strength 8)

| | code t=0 | code t=1 | prose t=0 | prose t=1 |
|---|---|---|---|---|
| nextcuda plain (no drafter: one-column products) | 21.4 | 20.7 | 20.9 | 20.8 |
| nextcuda plain, tile products (the drafted text's reference) | 15.4 | 15.2 | 15.3 | 15.2 |
| nextcuda + DFlash2, 7 drafts (default) | **42.6** | **33.8** | **28.0** | **24.7** |
| nextcuda + DFlash2, 5 drafts | 41.3 | 33.2 | 28.1 | 25.0 |
| nextcuda + DFlash2, 15 drafts | 40.7 | 31.7 | 26.4 | 23.1 |
| llama.cpp CUDA plain | 22.2 | 21.7 | 21.4 | 21.1 |
| llama.cpp CUDA + DFlash2, 3 drafts (its default) | 41.6 | 38.1 | 31.0 | 28.2 |
| llama.cpp CUDA + DFlash2, 15 drafts | 51.7 | - | 34.7 | - |

The figures are tokens a second.

- Prompts:
  - 4,041 tokens: 553 tok/s plain, 548 with the drafter (its injection included);
  - 5,968 tokens: 526 and 521. llama.cpp CUDA reads the 5,968-token prompt at 740.
- Peak VRAM while serving with the drafter: 14,636 MiB of 16,384, with 8K sessions. The load reports room for 70,722
  tokens of context.
- Pass cost by rows:

| rows | one-column products (ms) | tile products (ms) |
|---|---|---|
| 1 | 46 | 62 |
| 2 | 55 | 64 |
| 4 | 75 | 65 |
| 8 | 116 | 69 |

  Forced shapes of the one-column products (NS_NH_MMVQ) do not change their slope: 8 rows stay at ~96 ms or more.
- Where llama.cpp is ahead:
  - its 16-row verify is cheaper, and its one-row pass is not held to the verify's bits;
  - its prompt products are faster: Q5_K (attn_output of layers 36-39) has no tile product here and runs eight rows a
    call, and the attention for prompts does not split its keys.
  - A tile one-row pass as fast as the decode products, or a cheaper exact multi-row product (phase 4), closes the
    first gap.

## The tree (phases B-D)

Credit: the tree planner's network and weights (`llm/museglimmer/src/odds.rs`), its pricing of a node's children
(`tree::weigh`), the row floors and the echo index's voting are adapted from Sneo
(https://github.com/oscarsantanaarias/Sneo, src/drafttree.h and src/draftodds.h), MIT License, Copyright (c) 2026
Oscar Santana. odds.rs carries the notice.

- Each step grows a tree after the committed token (`tree.rs`), up to NS_MG_TREE nodes (default 31: 32 rows):
  - the drafter's block gives each depth its 16 candidates; a candidate's score after its parent is the selector's
    lattice, logit + successor[c] . (predecessor[parent] * gate);
  - the echo index holds the context's token pairs and where they occurred. The longest earlier matches of the path's
    last tokens vote (length squared) for the token that followed;
  - Sneo's planner (NS_MG_PLAN=net, default) prices each node's children from the 16 log-probabilities, the echo's
    vote and the target's recent entropy. The tree grows best first by path probability. Past 8, 16 and 24 rows it
    grows only when the next node is more likely than 0.01, 0.03 and 0.05 (NS_MG_TREE_GROW), since a pass's cost rises
    in steps of 8 rows.
- One pass verifies every node:
  - each row has its depth's position and a mask of its ancestors;
  - the attention reads a masked row's pass keys at their path positions (the j-th ancestor at p0 + j, one row a
    block), so the row sums the same terms in the same lanes, tiles and splits as a pass of its path alone. Without
    this the tree's text left the plain text after a few dozen tokens;
  - the products are bit-identical per row whatever the row count (tiles; Q5_K one column at a time up to 32 rows).
- Acceptance is plain decoding walked down the tree. The root's row draws the next token (argmax or `sample`, the
  same call a plain step makes). When a child holds that token, its row draws the next, and so on.
  - Each committed token is one draw from logits identical to a one-row pass's. Greedy and sampled text are
    therefore the undrafted text byte for byte, with the same seed.
  - For a fixed set of children, a level is kept with probability p(children). No exact scheme does better with the
    same children. Sneo draws one child from the draft's distribution and keeps it with min(1, p/q); that offers random
    children but uses other random numbers, so the text matches plain only in distribution.
- After the pass, the kept path's keys and values move to p0.. (`ns_mg_kv_keep`), and so do the drafter's waiting
  rows (`df_keep`; up to 48 rows wait).
- Checkpoints keep the cache's tokens, so the echo index survives a prompt-cache restore.

Pass cost by rows (tile products; `--rows-bench`, NS_ROWS_BENCH; includes copying every row's logits to the host):

| rows | 1 | 2 | 4 | 8 | 9 | 12 | 16 | 17 | 24 | 25 | 32 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ms | 62.8 | 64.6 | 65.4 | 68.1 | 75.0 | 75.9 | 79.2 | 84.9 | 88.0 | 96.7 | 103.1 |

8 rows cost 1.08 one-row passes and 32 rows 1.64. The one-row pass is still 62.8 ms against 46 ms for decode's
one-column products, which are not bit-identical across row counts at the same cost.

Speed (tokens a second; RTX A5000 laptop card; effort low; `--ignore-eos`; 256 tokens, edit 1,100; seed 7):

| | code t0 | code t1 | prose t0 | prose t1 | JSON t0 | JSON t1 | edit t0 | edit t1 |
|---|---|---|---|---|---|---|---|---|
| plain (tile products) | 15.5 | 15.3 | 15.3 | 15.2 | 15.3 | 15.2 | 14.9 | 14.7 |
| chain, 7 drafts | 42.9 | 33.9 | 28.1 | 24.8 | 70.6 | 68.4 | 75.8 | 71.1 |
| tree (NS_MG_ECHO=0) | 46.1 | 37.9 | 34.2 | 30.6 | 74.9 | 66.2 | 75.6 | 69.7 |
| tree + echo (default) | **47.6** | **39.0** | **34.2** | **30.7** | **74.7** | **69.2** | **152.0** | **128.3** |

- All 32 drafted runs are byte-identical to the plain run of the same prompt, temperature and seed (`--ids-out`,
  cmp).
- The edit prompt is a 143-line Python file with "rename `get` to `lookup`, add a docstring, output the whole file".
  Echo chains run up to 31 tokens deep there.
- The planner against the lattice's plain softmax, with the floors, 4-run mean: 37.9 against 36.8. Without floors, 31
  nodes is slower than 23.
- Peak VRAM, the edit run with an 8K session: 14,534 MiB.
- Tried and not kept:
  - Sneo's f16 tile product for Q4_K and Q5_K (halftile.h tileRows, one dequantization to half for up to 8 tokens).
    Q4_K, 4096 x 6656: 55.9 µs for 1 token and 63.9 µs for 8, against qwen35's tiles at 55.2 and 56.8. Q5_K: 63.8 and
    70.0 µs against one-column products at 48.4 and 107. About 2% of a 24-row pass; not wired.
  - My own f16 tensor-core product (all types). Slower than the int8 tiles everywhere. For the IQ types it ran at
    100-160 GB/s.
- Where the time goes:
  - At 24 rows the int8 tiles run IQ2_S at 104 GB/s, IQ3_S at 165-171 and IQ3_XXS at 154. One-column products run a
    single row at 290-385 GB/s.
  - A product reading IQ weights once for up to 32 rows near bandwidth would roughly halve the pass. That is the open
    lever.

## Row-invariant products (phase E, not kept)

The open lever above was tried as a family of 1-32-row products, row-count invariant, meant for plain decode and the
verify pass alike. The kernels, the bench and the full measurements are in `kernels/llm/museglimmer/bench/` (not
built). There are two numerics:
- int8 tensor cores, with Q8_1's per-32 activation scales;
- half tensor cores, with f32 sums and no per-piece float work. Its error against the exact product is 3.5e-4 to
  7.3e-4, against 5.4e-3 for the int8 paths.

Both are bit-identical across pass sizes on every shape. They do not beat the tile products, timed interleaved under
the card's sustained power cap (113 W, SM clock ~1275 MHz).

ffn_up (IQ3_S), µs:

| Product | 1 row | 8 rows | 16 rows | 32 rows |
|---|---|---|---|---|
| Tiles | 250 | 320 | 335 | 366 |
| int8 | 283 | 289 | 347 | 449 |
| Half | 288 | 295 | 387 | 609 |

They are even with the tiles at 1-8 rows elsewhere. IQ2_S is the exception: 255 µs against 279 at 1 row, 261 against
362 at 8. Q4_K favours the tiles throughout.

What bounds them:
- **The decode.** The i-quants' decode is shared-memory and instruction traffic. The one-column products hide it at
  1 row because they do little else.
- **The activation at many rows.** With 64 rows a block, a 32-row pass reads the activation 133 MB from L2 against
  57 MB of weights.
- **Timing.** Compute-heavy kernels drop with the clock under the cap, so single-shot kernel timings on this card
  vary by a third.

By the per-matrix numbers, about 26 ms of a 32-row pass's 103 ms is outside the products, against about 11 ms at 1
row. The tree's attention is the next place to look.

## Open

- Tool calls in Muse 1.5's `<atem:function_calls>` form are not parsed from the answer yet. The card says
  `tools: false`; the template renders tool definitions and past calls.
- The prompt products for Q5_K, and a split attention for long prompts.
