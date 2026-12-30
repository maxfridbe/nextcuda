# Muse Glimmer 1.5 30B on nextcuda (`llm/museglimmer`)

Meta's dense Muse Glimmer 1.5 (llama.cpp's `muse-glimmer`, src/models/muse-glimmer.cpp) with its DFlash2 drafter
(llama.cpp's `dflash`, src/models/dflash.cpp and dflash2.cpp, plus the greedy lattice walk in common/speculative.cpp).
One card holds both: unsloth's UD-IQ3_XXS (13.1 GB) and `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (1.9 GB), about 70K
tokens of context beside them. Card: model-cards/llm/muse-glimmer-1.5-30b-iq3xxs-16g.yml (not installed).

Phase A of the port (2026-12-24, branch muse-port): plain decode and prompt passes matched against llama.cpp, the
drafter's chain exact, the speed table below. Phases B-D (same day): a tree of up to 32 drafts verified in one pass,
with acceptance that keeps the text exactly the undrafted text, the context's echoes in the tree, and Sneo's fitted
tree planner; see "The tree" at the end. Phases E-G: the time outside the products, prefill, and long contexts (the
verify attention, fused small kernels, an opt-in tensor-core decode attention); see "Long contexts".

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
- Past what the card holds (to the model's 1M tokens) the full layers' caches grow and layers' matrices stream from
  pinned host memory (`long.rs`, NS_MG_LONG; "Contexts past the card" below).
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
- Checkpoints keep the cache's tokens, so the echo index survives a prompt-cache restore, and the drafter's window
  (below, 2026-12-30).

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
verify pass alike. The kernels, the bench and the full measurements were in `kernels/llm/museglimmer/bench/`
(never built; removed afterwards, kept in the history at commit 4e797d2). There are two numerics:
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

## The time outside the products, and prefill (phase F)

`NS_MG_PROF=1` lists a verify step's host phases; with `NS_PROFILE=gpu` it also lists each pass's card time by call
(stamps on the stream, no syncs). Before phase F, a tree+echo step on the code prompt (t=0) took 93.6 ms:
- the drafter's pass: 19.8 ms, 10.6 of them in the block attention borrowed from nemochonk (a grid of 8 key heads x
  key ranges, each warp's queries in turn);
- the target's pass: 73.6 ms. At 16 rows the products were 62 ms. The rest was attention 3.9, norms 2.0, post norms
  1.4, quantizing 1.6, the q/k norms 0.5, SwiGLU 0.6, the cache store 0.3 and the gate 0.3;
- planning, acceptance and keeping the accepted rows: 0.3 ms;
- at t=1, the walk read each visited row whole (808 KB), took its entropy in f64 and ran the host sampler's
  selection: 6.4 ms a step.

With every product skipped (a timing aid, not kept), a pass costs 4.9 ms at 1 row, 10.0 at 16 and 14.5 at 32, the
32 rows' logits copy included. The phase E estimate of ~26 ms at 32 rows was too high.

What was cut:
- **The drafter's attention** (`ns_mg_df_attn`): attn_k's tiles, a block per key head x 256 keys x 32 queries, then
  merged. The drafter's pass went from 19.3 to 9.2 ms. Drafts only.
- **Post norm and the next RMS norm in one launch** (`ns_mg_post_rms`): the same sums in the same order, so the
  logits stay bit-identical at 1, 16 and 64 rows a pass. Worth ~0.5 ms.
- **The sampled walk** (`ns_mg_top`): each row's 256 likeliest in `f32::total_cmp` order and its entropy, found on
  the card. The host sorts them as `sampling::dist` does and draws with `sampling::dist_top` and the sampler's own
  uniform, so the tokens are the same as `Sampler::sample`'s. Acceptance went from 6.4 to 0.7 ms a step.
- **A decode pass's attention over more blocks**: each key head's queries are spread over 2-4 blocks, with the same
  bits. A row's attention went from 2.46 to 1.49 ms at a short context, and from 5.11 to 3.54 at 4K. Tree passes
  measured no better and keep one block a row.
- **Prefill.** Prompt passes (more than 32 rows) attend on the tensor cores with `attn_tc_k`. It is adapted from
  Sneo's museLook (src/muse.h; MIT License, Copyright (c) 2026 Oscar Santana; notice in mg.cu). A warp takes one row,
  with its key head's 16 query heads as the 16 rows of an m16n8k16 product, using f16 operands and f32 sums. A
  512-row pass at 6K spent 298 ms in attention before and 29 ms after. The Q5_K matrices also gained tile products
  (`ns_q35_tiles_mmq_q5k`, kept out of `ns_q35_mmq_supported` so other engines keep their paths); they had been
  running eight rows a launch.
  - Prefill speed: 556 -> 783 tok/s at 4,041 tokens, and 527 -> 779 at 5,968 (llama.cpp: ~740).
  - Rounding: after a 4K prompt, 1,024 scored tokens against the old path give cos 0.99955 (min 0.9919), top-1
    99.9% and KL 0.0064. The old path against itself, scored in 16- and 512-row passes, gives KL 0.0092 and top-1
    99.7%.
  - Decode and verify passes are unchanged, so drafted text still equals plain. The plain text itself moves at near
    ties: the code prompt's diverges from token 35.
- **Retuned: 15 drafts.** In the tree, deeper drafts help where the text is predictable. JSON went from 78.5 to 99.7
  tok/s (t=0) and from 81.6 to 103.1 (t=1), and edit gained 2%; code and prose stayed within noise. A chain verifies
  all its drafts, so it keeps 7.

Tried, not kept:
- Greedy doubt tracking (`NS_MG_GREEDY_DOUBT=1`): code 48.5 -> 46.8, JSON 79.6 -> 78.3, edit 170.5 -> 168.0.
- Other growth floors, a 23-node cap, and key rows padded by one word.
- Opt-in only: `NS_MG_FAST1=1` runs one-row passes on decode's one-column products. Undrafted requests on a
  drafter-loaded engine go from 15.8 to 21.4 tok/s. Against the tile path, over 3,000 tokens scored one row a pass:
  KL 0.050, top-1 95.0%, perplexity 12.378 against 12.526. Undrafted text then differs from drafted.

Tokens a second (256 tokens, edit 1,100; seed 7; effort low), each cell t=0 / t=1. Every drafted run below equals
plain token for token:

| mode | code | prose | JSON | edit |
|---|---|---|---|---|
| plain, tile products (the reference) | 15.9 / 15.6 | 15.7 / 15.6 | 15.7 / 15.6 | 15.3 / 15.1 |
| chain, 7 drafts (its default) | 39.1 / 44.5 | 30.8 / 29.7 | 76.7 / 78.0 | 87.8 / 85.6 |
| chain, 15 drafts | 35.7 / 42.1 | 27.4 / 26.5 | 87.2 / 89.5 | 126.1 / 127.8 |
| **tree + echo (default)** | **47.2 / 51.2** | **35.3 / 34.4** | **99.1 / 102.8** | **170.2 / 186.6** |
| before phase F: chain | 42.9 / 33.9 | 28.1 / 24.8 | 70.6 / 68.4 | 75.8 / 71.1 |
| before phase F: tree + echo | 47.6 / 39.0 | 34.2 / 30.7 | 74.7 / 69.2 | 152.0 / 128.3 |

Peak VRAM, with a 6K prompt and drafting in an 8K session: 14,536 MiB. The load reports room for 70,500 tokens.

The code prompt's text changed at token 35 with the new prompt path, so its acceptance moved: t=0 now accepts fewer
drafts and t=1 more. On the old text, the drafter attention alone took code from 47.6 / 39.0 to 51.1 / 43.0.

## Long contexts (phase G)

Measured on 2026-12-24 on the same card. Every change below except the opt-in keeps the bits: the plain runs of the
speed table equal phase F's token for token, and every drafted run equals plain.

- **Verify attention, many queries a block (`attn_mq_k`, the default).** A chain or tree pass (2 to 32 rows) used to
  stage each 64-key tile once per row and convert every key and value half once per query. `attn_mq_k` keeps
  attn_k's arithmetic for every query (the dot over d in order, tiles and splits at absolute positions, the softmax
  per tile, the lane that holds each key and feature). Only the shape changes:
  - up to four rows (64 queries) a block, 16 warps;
  - the tile staged once for them, every load issued first, 16 bytes at a time (68-word rows, no bank conflicts);
  - each element converted once a warp, four weights a load;
  - under a mask, a row's own pass keys are read from the cache by that row.
  Its outputs equal attn_k's bit for bit on 30 synthetic configurations (1.5K, 4K and 16K keys; full and windowed;
  8 to 32 rows; random trees). NS_MG_ATTN_MQ=0 brings attn_k back. The kernel is bound by its arithmetic: without its
  staging loads a 32-row pass at 16K goes from 1,546 to 1,463 us, without its arithmetic to 212.
  One layer's attention, us (attn_k -> attn_mq_k):

  | rows | 1.5K | 4K | 16K | 16K, windowed layer |
  |---|---|---|---|---|
  | 8 (chain) | 68 -> 68 | 236 -> 148 | 757 -> 433 | 128 -> 85 |
  | 16 (tree) | 145 -> 113 | 460 -> 309 | 1,706 -> 851 | 223 -> 145 |
  | 24 (tree) | 215 -> 173 | 643 -> 312 | 2,626 -> 1,143 | 353 -> 225 |
  | 32 (tree) | 286 -> 195 | 842 -> 452 | 3,346 -> 1,536 | 458 -> 265 |

  A tree pass's attention, 16 / 24 / 32 rows: after a 4K prompt 19.4 / 26.9 / 35.4 -> 11.3 / 16.6 / 20.4 ms; after
  16K 40.3 / 57.8 / 74.1 -> 20.3 / 30.3 / 42.9 ms.
- **Fused small kernels (same bits, under NS_MG_FUSE).** The attention gate and the SwiGLU now run inside the launch
  that quantizes the next product's input for the tile products. The q and k norms run in one launch that also stores
  the keys and values. In a 16-row pass at 4K those kernels went from 3.37 to 2.69 ms; plain decode went from 16.0 to
  16.2 tok/s.
- **Opt-in: tensor-core decode and verify attention (`NS_MG_ATTN_TCV=1`).** `attn_tcv_k` uses the arithmetic of the
  prompt's attn_tc_k (adapted from Sneo's museLook; MIT notice in mg.cu) for passes of 1 to 32 rows. It splits and
  tiles at absolute key positions like attn_k, so a row's result does not depend on the rows beside it, and drafted
  text still equals undrafted text with it on. Each warp takes a row and each block 8 rows (4 and 16 measured slower).
  Under a mask, the pass's own keys sit in a shared slab, and each lane points its matrix loads at its row's path
  keys. Its rounding differs from attn_k's (f16 queries and weights), so it is not the default.
  - One layer's attention, 16 / 32 tree rows: at 4K 309 / 452 -> 66 / 127 us; at 16K 851 / 1,536 -> 203 / 393 us. A
    decode row costs about the same as before (41 -> 39 us at 1.5K; 172 -> 94 us at 16K on a full layer).
  - Scored against the default path, 256 tokens a prompt, 16 rows a pass (each prompt's plain continuation):

    | prompt | KL mean | KL max | top-1 same | perplexity (default -> TCV) |
    |---|---|---|---|---|
    | code, 1.5K | 0.00147 | 0.052 | 98.4% | 1.1143 -> 1.1156 |
    | code, 4K | 0.00176 | 0.121 | 99.6% | 1.1190 -> 1.1207 |
    | code, 16K | 0.00158 | 0.036 | 98.0% | 1.1663 -> 1.1705 |
    | prose, 4K | 0.00351 | 0.063 | 97.7% | 1.3240 -> 1.3351 |
    | prose, 16K | 0.00360 | 0.068 | 96.9% | 1.3058 -> 1.3093 |

    For scale: the default path scored against itself in 16-row and 512-row passes gives KL 0.0092 (phase F).

Tokens a second, 256 tokens (edit 1,100), seed 7, effort low; each cell t=0 / t=1. Runs repeat within about 2%:

| mode | code | prose | JSON | edit |
|---|---|---|---|---|
| plain, tile products (the reference) | 16.1 / 15.8 | 15.8 / 15.7 | 15.7 / 15.7 | 15.4 / 15.2 |
| chain, 7 drafts | 38.8 / 43.8 | 30.2 / 29.3 | 75.6 / 77.2 | 87.8 / 86.1 |
| **tree + echo (default)** | **47.8 / 51.7** | **35.5 / 34.7** | **99.8 / 103.4** | **177.3 / 194.5** |
| tree + echo, NS_MG_ATTN_TCV=1 | 48.2 / 50.8 | 35.6 / 33.3 | 101.0 / 101.5 | 223.2 / 212.0 |
| phase F, tree + echo | 47.2 / 51.2 | 35.3 / 34.4 | 99.1 / 102.8 | 170.2 / 186.6 |

After a long prompt (doc4k or 58 KB of Rust, then a code or prose request; 256 tokens, t=0 / t=1):

| prompt | plain, tile products | tree+echo, attn_k (NS_MG_ATTN_MQ=0) | **tree+echo (default)** | tree+echo, NS_MG_ATTN_TCV=1 |
|---|---|---|---|---|
| code, 1.5K | 15.4 / 15.4 | 56.5 / 42.4 | **57.2 / 43.1** | 52.8 / 46.0 |
| prose, 1.5K | 15.4 / 15.4 | 33.8 / 31.1 | **34.6 / 32.0** | 35.9 / 32.2 |
| code, 4K | 15.3 / 15.2 | 43.7 / 36.9 | **46.3 / 39.3** | 51.6 / 46.4 |
| prose, 4K | 15.3 / 15.2 | 28.5 / 26.9 | **30.2 / 28.5** | 30.6 / 32.5 |
| code, 16K | 14.9 / 14.8 | 35.3 / 43.2 | **41.7 / 51.7** | 41.4 / 56.5 |
| prose, 16K | 14.9 / 14.8 | 23.6 / 21.8 | **27.8 / 25.6** | 29.6 / 30.6 |

The attn_k column at 4K and 16K was run before the fused kernels, which save about 0.5 ms a pass. Runs of the same
text repeat within about 5% here, because the tree's shape depends on measured pass costs.

With NS_MG_ATTN_TCV=1 the text differs from the default's (other rounding), so its acceptance differs too. Its drafted
runs equal its own plain runs.

Where a tree+echo step goes (code, t=0, 256 tokens; ms a pass on the GPU):

| | before (94da015) | after (default) | NS_MG_ATTN_TCV=1 |
|---|---|---|---|
| 4K: a step (host) | 107.2 | 99.1 | 91.8 |
| 4K: the draft | 10.7 | 11.1 | 11.5 |
| 4K: a 16-row pass: attention / products / the rest | 19.4 / 63.0 / 5.8 | 11.6 / 65.1 / 5.3 | 4.3 / 66.7 / 5.4 |
| 4K: a 32-row pass: attention / products / the rest | 35.4 / 74.4 / 6.7 | 20.9 / 77.4 / 6.2 | 5.6 / 80.5 / 6.4 |
| 16K: a step (host) | 126.5 | 108.6 | 95.4 |
| 16K: a 16-row pass: attention / products / the rest | 40.3 / 61.9 / 5.7 | 20.4 / 64.9 / 5.3 | 6.5 / 67.0 / 5.4 |
| 16K: a 24-row pass: attention / products / the rest | 57.8 / 67.3 / 6.1 | 30.5 / 70.8 / 5.6 | 8.7 / 74.3 / 5.8 |

The products and the drafter run the same kernels in all three columns. Their times rose by 3-8% over the later
runs, most likely because the clock varies under the card's 113 W cap.

Peak VRAM, drafting after the 17K prompt in a 20,480-token session: 14,692 MiB.

Tried, not kept:
- **A smaller drafter.** Its matrices were requantized from unsloth's Q8_0 drafter with ggml's own quantizers, the
  rest kept as in the Q4_K_M file. With ffn in IQ3_S the drafter's products went from 5.69 to 6.37 ms a pass, and
  with Q2_K to 7.31 ms; acceptance stayed the same (194, 195 and 193 of 256 on code). The tile products for those
  types are bound by decoding the weights, not by reading them, so Q4_K stays.
- **CUDA graphs.** The passes are already bound by the GPU. In a 4K tree step the host spends 87.5 ms on the pass
  and the GPU 87.4; the draft takes 10.9 ms on the host and 10.4 on the GPU. Graphs could save about 0.5 ms a step.

## The products (phase H)

Measured on 2026-12-25 (UTC) on the same card. Every change below keeps the bits: the plain runs with the new options
off (NS_MG_TILE_OPTS=0) and on equal each other token for token on every prompt of the speed table, and every drafted
run equals plain.

The chat template writes the day's date into the prompt (token 39 of these prompts). When the UTC date changes, the
prompt changes, and so does the text: today's plain runs differ from phase G's (2026-12-24) from the 6th to the 97th
token. That is the date, not the numbers. Compare runs only within one UTC day.

What holds mq_k back at one row, measured by switching its parts off (IQ3_S ffn_gate, one row; the results are wrong,
only the times count): all of it 299 us; no codebook lookups 265; the weight loads served from L1 instead of DRAM 196;
no mma 260; no lookups and no loads 143; everything skipped 93. Its loads are not overlapped with its work, and its
kernels sit at the 128-register cap of two 256-thread blocks an SM (many spill).

- **The last wave over every slot (NS_MG_TILE_OPTS bit 0, default on).** FFN gate and up have 19,968 rows: 156 tiles of
  128 rows on 96 slots (two blocks on each of 48 SMs), so the second wave runs 60 tiles and leaves 36 slots idle. That
  wave costs nearly as much as the first: on an IQ3_S gate at one row, 12,288 rows take 132 us, 13,824 rows 202 and
  19,968 rows 248. Where plain tiling leaves the last wave under 90% full, the waves before it keep their 128-row
  tiles, and the remaining rows go to every slot in tiles of a multiple of 16 rows (gate and up: 96 tiles of 80 rows).
  Each row is still summed whole by one block in K order; only the block changes. Gate and up are 11-12% faster at 1,
  16 and 32 rows (IQ3_S gate at one row 286 -> 253 us). A last wave fuller than 90% is left alone: output.weight's
  1,579 tiles got slower split.
- **IQ2_S's codebook in shared memory (bit 1, default on).** The 1,024-entry codebook (8 KB) was read from global
  memory through L1. It now fits beside the tile at two blocks an SM, because the types without mins no longer reserve
  the mins' 2 KB. That is 5% off IQ2_S alone. With bit 0, the IQ2_S gate and up of a layer take 599 -> 500 us at one
  row and 758 -> 636 at 16.
  Bits 0 and 1 together, over every distinct matrix of the model (layer 0's, each other type's first, output.weight):
  one row 5,470 -> 5,077 us, 16 rows 6,661 -> 6,168, 32 rows 8,281 -> 7,800.
- **One row on a warp-a-row kernel with the tiles' arithmetic (bit 2, default on).** This is candidate 3, "two kernels,
  one arithmetic", without the opt-in. `v1_k` reproduces mq_k's sums exactly, so it is the default for one input row
  of the wide IQ3_S, IQ3_XXS, IQ2_S and Q4_K matrices (the ones mq_k takes). The tensor-core kernel for 2 to 32 rows
  is mq_k itself.
  - A warp takes a matrix row and a lane takes one 32-value piece at a time. The lane's integer dot with x comes from
    dp4a, which gives the same integer as mq_k's mma. It is multiplied by the piece's scale, and the half's four pieces
    and the mins are summed as exact integers.
  - One lane then takes mq_k's float steps in K order (`acc += (dx * d) * ai` a half; Q4_K
    `acc += dx * (d * ai - dmin * mins)`). It restarts at each stream-k part that mq_go's blocks make of the row's tile
    (`mq_blocks`, shared with mq_go), and adds the parts up in mq_fixup_k's order: the last one, plus the earlier ones
    summed from the latest back.
  - Its outputs equal mq_k's bit for bit on every distinct matrix, including the stream-k ones (attn_gate,
    attn_output, ffn_down).

  One row, us (mq_k -> v1_k):

  | matrix | rows x K | mq_k | v1_k |
  |---|---|---|---|
  | ffn_gate IQ3_S | 19,968 x 6,656 | 243 | 173 |
  | ffn_gate IQ3_XXS | 19,968 x 6,656 | 245 | 177 |
  | ffn_gate IQ2_S | 19,968 x 6,656 | 248 | 167 |
  | ffn_gate Q4_K | 19,968 x 6,656 | 235 | 215 |
  | ffn_down IQ3_S | 6,656 x 19,968 | 238 | 187 |
  | ffn_down Q4_K | 6,656 x 19,968 | 229 | 224 |
  | attn_gate IQ3_XXS | 4,096 x 6,656 | 58 | 50 |
  | attn_output IQ3_S | 6,656 x 4,096 | 59 | 50 |
  | output.weight Q4_K | 202,048 x 6,656 | 2,316 | 2,199 |

  The one-column products (no drafter, other bits) take 122-181 us on the same gate matrices, so about 25 us a matrix
  is left.

Where a tree+echo step goes after a long prompt (code, t=0, 256 tokens; ms on the GPU; NS_MG_TILE_OPTS=0 -> default).
The rest of the pass is unchanged; it moved by 1-3% with the card's clock between the two runs:

| | 4K | 16K |
|---|---|---|
| a step (host) | 99.5 -> 97.4 | 111.2 -> 108.5 |
| a 16-row pass | 82.3 -> 80.2 | 92.8 -> 90.2 |
| a 16-row pass: gate and up | 34.1 -> 30.9 | 34.9 -> 31.4 |
| a 24-row pass | 94.1 -> 92.0 | 109.0 -> 106.2 |
| a 32-row pass | 103.8 -> 101.4 | 125.2 -> 123.0 |
| the draft | 10.9 -> 10.9 | 11.1 -> 11.0 |
| tok/s | 48.5 -> 49.6 | 41.9 -> 42.9 |

Tokens a second, 256 tokens (edit 1,100), seed 7, effort low; each cell t=0 / t=1. Every drafted run equals its plain
run, and the plain runs with the options off equal those with them on:

| mode | code | prose | JSON | edit |
|---|---|---|---|---|
| plain, tile products (the reference) | 17.1 / 17.3 | 17.4 / 17.3 | 17.3 / 17.3 | 16.9 / 16.7 |
| chain, 7 drafts | 46.7 / 43.1 | 31.5 / 25.9 | 83.3 / 72.2 | 88.3 / 86.3 |
| **tree + echo (default)** | **52.0 / 51.4** | **36.1 / 30.2** | **100.1 / 101.3** | **178.7 / 196.3** |
| plain, NS_MG_TILE_OPTS=0 (phase G's products) | 15.1 / 15.1 | 15.2 / 15.1 | 15.1 / 15.1 | 14.8 / 14.7 |
| tree + echo, NS_MG_TILE_OPTS=0 | 50.1 / 49.4 | 34.7 / 29.0 | 96.4 / 97.6 | 172.7 / 190.0 |

After a long prompt (doc4k or 58 KB of Rust, then a code or prose request; 256 tokens, t=0 / t=1). Every drafted run
equals its plain run; the plain runs with the options off equal those with them on:

| prompt | plain, tile products | **tree+echo (default)** | plain, NS_MG_TILE_OPTS=0 | tree+echo, NS_MG_TILE_OPTS=0 |
|---|---|---|---|---|
| code, 1.5K | 16.8 / 16.9 | **59.8 / 46.1** | | |
| prose, 1.5K | 16.9 / 16.9 | **35.1 / 32.3** | | |
| code, 4K | 16.8 / 16.7 | **48.8 / 37.8** | 14.8 / 14.7 | 47.2 / 36.6 |
| prose, 4K | 16.7 / 16.7 | **28.6 / 25.7** | | |
| code, 16K | 16.3 / 16.2 | **43.0 / 42.4** | 14.5 / 14.4 | 41.8 / 41.2 |
| prose, 16K | 16.3 / 16.2 | **28.6 / 26.4** | | |

Peak VRAM, drafting after the 17K prompt in a 20,480-token session: 14,692 MiB (as before).

Tried, not kept (all on the model's own weights, in a product bench that checks each variant's bits against the
default's):

| idea | result |
|---|---|
| an L2 prefetch of the tile's next chunk (`prefetch.global.L2`) | 30-50% slower |
| a conflict-free swizzle of the staged weights (slot bit 3 into the bank) | about 1%, within the noise |
| the grid types' raw bytes read a chunk ahead into registers | 5% slower (16 rows 933 -> 992 us on three gate matrices): at the register cap, more spills |
| the weights laid out tile by tile, each tile's chunk contiguous | no gain (one row 729 -> 727 us, 16 rows 866 -> 921) |
| kmm_k (the pipelined loader / multiplier kernel) for every matrix | gate and up keep their bits but take twice as long at 1-32 rows (the matrices of the model 4,706 -> 10,709 us at one row); where mq_k splits a row, the bits differ |
| v1_k's loop unrolled by two | the same or slower (IQ3_S gate 173 -> 176 us, Q4_K gate 215 -> 233) |

Not built:
- A dp4a product for 2 to 32 rows on v1_k's plan. It would have to read each row's x for every matrix row. At 16 rows
  that is 16 KB of shared-memory reads per warp step, about 270 us for a gate matrix at 128 bytes a clock. mq_k takes
  about 300 us there, so it would not be cheaper.
- q, k, v and attn_gate in one launch: about 1.5-1.9 ms a pass, because k and v each take 18 us for 1 MB. It needs
  kmm_k's K split reproduced to keep the bits.
- The Q5_K matrices (four layers' attention) on their tile products (`ns_q35_tiles_mmq_q5k`, which prompts already use)
  at verify sizes too, not 8 rows a launch on the row products: about 1.5 ms a 16-row pass. It changes plain's
  rounding, so it would be opt-in.

## Verify passes on fragment-decoding tiles (phase I)

Measured on 2026-12-25 (UTC) on the same card, so these runs can be compared with phase H's. Every change keeps the
bits. Each kernel matches the one it replaces on every distinct matrix of the model at 2 to 32 input rows, checked in a
product bench on the model's own weights. Every drafted run equals its plain run, and runs with phase H's products
(NS_MG_TILE_OPTS=7 NS_MG_QKV=0) equal the default ones.

Where mq_k's time went at 2 to 32 rows. Parts were switched off one at a time in a copy of the new kernel; the results
are wrong, and only the times count. IQ3_S ffn_gate at 16 rows took 265-271 us with everything on, 259 without the
codebook lookups, 276 without the mma, 184 without the weight fetches and 176 with fetches only (324 GB/s). Q4_K
ffn_gate took 193 with everything on, 121 for the arithmetic alone and 184 for the fetches alone (406 GB/s). Q4_K is
therefore at the memory bound. IQ3_S's fetches and decoding overlap poorly.

- **mr_k: the weights decoded straight into the mma fragments (NS_MG_TILE_OPTS bit 16, default on; the default
  options are now 23).** Q4_K, IQ3_XXS and IQ3_S at 2 to 32 input rows.
  - mq_k decodes a tile's 128 rows into an int8 tile in shared memory, then reads the tile back through ldmatrix.
    mr_k skips that tile. Each warp copies the raw blocks of its 16 rows one chunk ahead (cp.async, two buffers per
    warp), and each lane decodes only the values that its A fragments hold.
  - Lane q takes 4-value groups 2q and 2q+1 of a 32-value piece. x's B fragments read the same values, so the piece's
    k order is permuted alike on both sides and the integer dot products are unchanged. IQ3 codebook bytes are never
    0, so the signs go on with a 4-bit mask and no select.
  - Tiles, stream-k shares, the last-wave spread, the fixup, the integer sums and the float steps are all mq_k's, so
    the bits are too.
  - 16 rows, us (option 7 -> 23):

    | matrix | rows x K | before | after |
    |---|---|---|---|
    | ffn_gate Q4_K | 19,968 x 6,656 | 282 | 202 |
    | ffn_down Q4_K | 6,656 x 19,968 | 287 | 227 |
    | ffn_gate IQ3_XXS | 19,968 x 6,656 | 316 | 288 |
    | ffn_down IQ3_S | 6,656 x 19,968 | 251 | 236 |
    | attn_q Q4_K | 4,096 x 6,656 | 67 | 57 |
    | attn_output IQ3_S | 6,656 x 4,096 | 70 | 60 |
    | attn_gate IQ3_XXS | 4,096 x 6,656 | 65 | 60 |
    | output.weight Q4_K | 202,048 x 6,656 | 3,208 | 2,060 |
    | every distinct matrix | | 6,619 | 5,142 |

    The same over every distinct matrix: 2 rows 4,923 -> 4,213 us, 24 rows 7,822 -> 6,273, 31 rows 7,723 -> 6,902.
  - The IQ3_S gate and up are even in the bench (325 -> 322 us at 16 rows) but faster in the engine, where the card
    runs at its power cap: 30.5 -> 29.2 ms of a 16-row pass. So every IQ3_S shape takes mr_k.
  - IQ2_S (gate and up in 8 layers) and the Q5_K matrices stay on mq_k and the row products.
- **q, k, v and attn_gate in one launch (NS_MG_QKV, default on).** `ns_q35_tiles_mmq4` runs 2 to 4 products of one x
  (Q4_K, then IQ3_XXS or IQ3_S) as one mrf_k launch. Each matrix gets the thread blocks its own launch would have had:
  mr_go's stream-k shares for q and the gate, and kmm_go's K split for the 256-row k and v, through the same mr_k
  body. A second launch then adds up the parts in mq_fixup_k's and ksum_k's order. That is 2 launches a layer instead
  of 8. q/k/v/gate in a 16-row pass took 10.4 -> 8.3 ms.

Where a tree+echo step goes (t=0, 256 tokens; ms on the GPU; phase H's products -> phase I's):

| | short prompt (187) | 4K | 16K |
|---|---|---|---|
| a step (host) | 87.7 -> 79.3 | 96.9 -> 88.5 | 106.9 -> 98.7 |
| a 16-row pass | 73.6 -> 66.3 | 79.9 -> 72.7 | 89.0 -> 81.8 |
| a 24-row pass | 80.7 -> 74.0 | 91.5 -> 84.6 | 104.4 -> 98.3 |
| a 32-row pass | 87.8 -> 83.6 | 100.6 -> 95.4 | 121.0 -> 115.7 |
| 16-row pass: gate and up | 31.2 -> 28.9 | 30.8 -> 28.3 | 31.0 -> 28.4 |
| 16-row pass: down | 15.1 -> 13.8 | 14.9 -> 13.6 | 15.0 -> 13.6 |
| 16-row pass: q, k, v, gate | 10.9 -> 8.1 | 10.7 -> 8.0 | 10.8 -> 8.0 |
| 16-row pass: attn_output | 4.5 -> 4.1 | 4.5 -> 4.1 | 4.5 -> 4.1 |
| 16-row pass: attention | 4.1 -> 4.3 | 11.3 -> 11.7 | 20.0 -> 20.6 |
| 16-row pass: output head | 2.4 -> 1.9 | 2.4 -> 1.9 | 2.4 -> 1.9 |
| the draft (16 rows) | 10.2 -> 8.6 | 10.9 -> 9.4 | 10.9 -> 9.3 |
| the draft: d.prod | 6.0 -> 4.9 | 5.9 -> 4.8 | 5.9 -> 4.8 |
| the draft: d.head | 2.4 -> 1.9 | 2.4 -> 1.9 | 2.4 -> 1.9 |
| tok/s | 52.9 -> 58.7 | 49.8 -> 54.6 | 43.5 -> 47.2 |

Tokens a second, 256 tokens (edit 1,100), seed 7, effort low; each cell is t=0 / t=1. Every drafted run equals its
plain run:

| mode | code | prose | JSON | edit |
|---|---|---|---|---|
| plain, tile products (the reference) | 17.3 / 17.3 | 17.3 / 17.3 | 17.3 / 17.3 | 16.9 / 16.7 |
| chain, 7 drafts | 53.0 / 48.8 | 35.6 / 29.3 | 94.2 / 81.6 | 99.5 / 97.3 |
| **tree + echo (default)** | **57.6 / 56.9** | **40.2 / 33.6** | **108.2 / 110.0** | **192.9 / 211.0** |
| plain, phase H products (NS_MG_TILE_OPTS=7 NS_MG_QKV=0) | 17.1 / 17.1 | 17.2 / 17.1 | 17.2 / 17.1 | 16.8 / 16.6 |
| tree + echo, phase H products | 51.7 / 51.0 | 35.9 / 30.0 | 99.4 / 100.5 | 177.6 / 195.0 |

After a long prompt (doc4k, or 58 KB of Rust, then a code or prose request; 256 tokens, t=0 / t=1). Every drafted run
equals its plain run:

| prompt | plain, tile products | **tree+echo (default)** | tree+echo, phase H products |
|---|---|---|---|
| code, 1.5K | 16.8 / 16.9 | **65.6 / 50.5** |  |
| prose, 1.5K | 16.9 / 16.9 | **38.7 / 35.7** |  |
| code, 4K | 16.8 / 16.7 | **53.6 / 41.7** | 48.6 / 37.8 |
| prose, 4K | 16.8 / 16.7 | **31.7 / 28.6** |  |
| code, 16K | 16.4 / 16.2 | **46.9 / 46.1** | 43.1 / 42.4 |
| prose, 16K | 16.3 / 16.2 | **31.4 / 28.9** |  |

Peak VRAM, drafting after the 17K prompt in a 20,480-token session: 14,694 MiB (as before).

Tried and not kept (bits checked in the product bench in each case):

| idea | result |
|---|---|
| mq_k in half-tile blocks (64 rows, 128 threads, four blocks an SM) for every launch | gate and up slower (IQ2_S 282 -> 360 us at 16 rows, IQ3_S 242 -> 267); split matrices 3-5% faster (IQ3_S down 266 -> 254). Briefly kept for split IQ3_S with K > 8,192, then replaced by mr_k |
| L2::128B / 256B prefetch hints on mr_k's cp.async | no gain; with 256B, Q4_K gate 192 -> 236 us |
| mr_k's x read from global (L2) inside the loop, not staged | IQ3_S gate 273 -> 433 us |
| three copy stages instead of two | IQ3_XXS gate 305 -> 301 us, within the noise |
| x in two shared buffers, one barrier a chunk instead of two (where two blocks an SM still fit: 8 and 16 rows) | engine step 79.4 / 81.6 -> 80.0 / 81.7 ms (two interleaved rounds): nothing |
| IQ2_S on mr_k (two k16 mma a piece, a scale per 16) | bench gate 249 -> 232 us at 8 rows, 297 -> 286 at 16; engine step 79.4 / 81.6 -> 80.4 / 81.6 ms: nothing under the power cap |
| the tree's growth floors (NS_MG_TREE_GROW; default 0.01, 0.03, 0.05); tree+echo tok/s, code and prose at t0 / t1, interleaved | 0.02, 0.06, 0.1: code +1.7%, prose -0.2% (means of four runs each); 0.01, 0.05, 0.1 and 0.03, 0.08, 0.15 the same within 1-3%; 0.005, 0.015, 0.03: 5% slower. The new pass costs leave the default near the best, so it is unchanged |

## Fewer instructions under the power cap, and a tree's keys from the tile (phase J)

Measured on 2026-12-25 (UTC) on the same card, so these runs can be compared with phase I's. Every change keeps the
bits. The products match the kernels they replace on every distinct matrix of the model at 2 to 32 rows (product bench,
the model's own weights). The attention's outputs hash the same as `attn_k`'s (a bench of random keys at 2 to 32 rows
and 60 to 16K keys, chains and trees, in and out of a window, passes over tile edges). Every drafted run equals its
plain run, and runs with phase I's products (NS_MG_TILE_OPTS=23) equal the default ones.

The card holds its 115 W software power cap all through generation: nvidia-smi samples every 100 ms in a code run read
about 114 W, the SM clock at 1,170-1,305 MHz (1,815 uncapped), and the throttle reason is the software power cap. An
instruction left out of a product therefore makes room for a faster clock, even where the bytes should set the pace.

- **mr_k with fewer instructions (NS_MG_TILE_OPTS bit 32; the default options are now 119 with bit 64).**
  - IQ3_S's index bits, scales and signs come from words read once a chunk. Its codebook bytes are odd (1..15), so a
    negative value is the byte xor 0xfe: the sign mask spreads with one multiply and one byte permute, and no select.
  - Every type's raw blocks are copied with pointers set once a tile. Only the matrix's last row can run past its end,
    at the last chunk, where the old per-word copy still runs.
  - mr_k<IQ3_S, 16>'s loop is 763 instructions a chunk instead of 867, at 105 registers instead of 122.
    <IQ3_S, 32> no longer spills.
  - 16 rows, us (opts 23 -> 55): IQ3_S gate 255 -> 182, up 256 -> 181, down 286 -> 217; IQ3_XXS gate 269 -> 195,
    attn_gate 60 -> 48; every distinct matrix 2,792 -> 2,442. Q4_K was already at the memory bound: unchanged.
  - Engine, code t=0, three interleaved rounds: a step 79.6 -> 70.7 ms, a 16-row pass 66.3 -> 57.5 ms (gate and up
    28.8 -> 23.1, down 13.8 -> 11.4, q/k/v/gate 8.1 -> 7.35).
- **IQ2_S's verify passes on mr_k (bit 64).** Each 16 values get their own k16 product and scale. The halves' integer
  sums are the tiles' sums, and the float steps are the same. IQ2_S gate at 16 rows: 302-328 -> 220-238 us. In the
  engine, gate and up in a 16-row pass went 23.0 -> 21.8 ms and a step 70.2 / 70.9 -> 69.2 / 69.8 ms (two interleaved
  rounds). Phase I's attempt saved nothing. With bit 32's fetch and the lower power draw, it now does.
- **A tree's own keys from the staged tile (`attn_mq_k`).**
  - The tile stages the pass's nodes at their positions; it used to stage zeros there. A row's path node at each depth
    comes once a block from the mask, a lane a depth. Its dot is the staged node's, from the lane that holds it, and its
    value comes from the tile.
  - The cache is read only for a node past the tile. A node's slot is never before its key's position.
  - Past the pass's keys, the value loop added a weight and a value of zero for each remaining key. fmaf(0, 0, a) is
    a + 0, however many times, so one + 0 does the same.
  - A 16-row pass's attention at a short context took 4.33 -> 3.52 ms, 24 rows 5.34 -> 4.16, 32 rows 7.38 -> 5.30.
- **The verify attention's block shape by waves.** Four rows a block (16 warps, one block an SM) or one (8 warps, two
  an SM), whichever's waves take less time. A four-row block takes about 1.9 times a one-row block (A5000 laptop, 8-32
  rows, 0.2K-16K keys). In a window, where the first split is short, it is always one row a block. For a 16-row pass:
  at 4K keys 289 -> 245 us, in a 2K window 149 -> 140.
- The drafter's products are listed by kind in NS_MG_PROF (d.proj, d.qkv, d.o, d.gu, d.down).

Where a tree+echo step goes (code, t=0, 256 tokens; ms on the GPU; phase I -> phase J):

| | short prompt (187) | 4K | 16K |
|---|---|---|---|
| a step (host) | 79.3 -> 68.4 | 88.5 -> 79.3 | 98.7 -> 89.6 |
| a 16-row pass | 66.3 -> 55.5 | 72.7 -> 63.9 | 81.8 -> 72.3 |
| a 24-row pass | 74.0 -> 63.2 | 84.6 -> 74.2 | 98.3 -> 90.2 |
| a 32-row pass | 83.6 -> 70.9 | 95.4 -> 86.3 | 115.7 -> 103.6 |
| 16-row pass: gate and up | 28.9 -> 21.9 | 28.3 -> 21.9 | 28.4 -> 21.5 |
| 16-row pass: down | 13.8 -> 11.6 | 13.6 -> 11.6 | 13.6 -> 11.5 |
| 16-row pass: q, k, v, gate | 8.1 -> 7.3 | 8.0 -> 7.4 | 8.0 -> 7.2 |
| 16-row pass: attn_output | 4.1 -> 4.0 | 4.1 -> 4.0 | 4.1 -> 3.9 |
| 16-row pass: attention | 4.3 -> 3.5 | 11.7 -> 11.7 | 20.6 -> 20.9 |
| 16-row pass: output head | 1.9 -> 1.9 | 1.9 -> 1.9 | 1.9 -> 1.9 |
| 16-row pass: norms, quantizing, SwiGLU, gate | 4.7 -> 4.8 | 4.6 -> 4.8 | 4.7 -> 4.8 |
| the draft (16 rows) | 8.6 -> 8.5 | 9.4 -> 9.4 | 9.3 -> 9.4 |
| tok/s | 58.7 -> 68.1 | 54.6 -> 60.9 | 47.2 -> 52.0 |

The attention at 4K and 16K moved within the runs' spread in 16-row passes. A 16-row pass there mostly keeps the
four-row shape it had. The tree's own keys save about 0.8 ms of a 16-row pass and 1.2 of a 24-row one at any length.
The "phase I products" runs below still have phase J's attention: at 4K and 16K they match phase I's table.

Tokens a second, 256 tokens (edit 1,100), seed 7, effort low; each cell is t=0 / t=1. Every drafted run equals its
plain run:

| mode | code | prose | JSON | edit |
|---|---|---|---|---|
| plain, tile products (the reference) | 18.0 / 17.5 | 17.4 / 17.3 | 17.3 / 17.4 | 17.0 / 16.7 |
| chain, 7 drafts | 65.0 / 58.5 | 42.9 / 35.1 | 113.3 / 97.1 | 118.8 / 115.0 |
| **tree + echo (default)** | **68.6 / 66.9** | **47.2 / 39.5** | **125.2 / 127.4** | **224.4 / 244.5** |
| tree + echo, phase I products (NS_MG_TILE_OPTS=23) | 58.9 / 57.6 | 40.5 / 33.8 | 109.4 / 111.1 | 197.7 / 216.3 |
| tree + echo in phase I's table | 57.6 / 56.9 | 40.2 / 33.6 | 108.2 / 110.0 | 192.9 / 211.0 |

After a long prompt (doc4k, or 58 KB of Rust, then a code or prose request; 256 tokens, t=0 / t=1). Every drafted run
equals its plain run:

| prompt | plain, tile products | **tree+echo (default)** | tree+echo, phase I products | phase I's table |
|---|---|---|---|---|
| code, 1.5K | 16.8 / 16.8 | **75.3 / 58.1** |  | 65.6 / 50.5 |
| prose, 1.5K | 16.9 / 16.8 | **44.7 / 41.3** |  | 38.7 / 35.7 |
| code, 4K | 16.8 / 16.8 | **61.1 / 47.5** | 53.6 / 41.5 | 53.6 / 41.7 |
| prose, 4K | 16.7 / 16.6 | **36.0 / 32.4** |  | 31.7 / 28.6 |
| code, 16K | 16.4 / 16.2 | **52.3 / 51.2** | 46.4 / 45.5 | 46.9 / 46.1 |
| prose, 16K | 16.3 / 16.2 | **35.4 / 32.5** |  | 31.4 / 28.9 |

Tried and not kept:

| idea | result |
|---|---|
| the odd-byte sign alone (on top of the once-a-chunk words) | a step 70.6 -> 70.6 ms: nothing measurable; kept inside bit 32 for its fewer instructions |
| the drafter's q, k and v in one launch (`matmul_many`, as the target's q/k/v/gate) | d.qkv 0.732 -> 0.730 ms: each matrix's blocks fill the card on their own, so one launch saves nothing |
| fewer, longer stream-k shares for the 4K-row products (least chunks a block 4, 13 or 26 against 2) | the bits change (the K split moves), and q/gate/attn_output at 16 rows took 274 -> 274-302 us |
| the tree's growth floors, prose t=1 (means of three interleaved runs) | default (0.01, 0.03, 0.05) 39.4 tok/s; 0.005, 0.02, 0.04: 38.5; 0.02, 0.05, 0.08: 39.0; the soft planner 35.7 |
| tree size, draft count and echo at t=1 (means of three interleaved runs) | code: default 67.1, 23 nodes 67.2, 11 drafts 67.0, no echo 67.8; prose: 39.6 for all four. All within the runs' spread: the defaults stay (the echo is what makes edits fast) |
| 82 or 164 for every verify attention (bench, us a call, 16 rows) | short context 39.5 / 82.5, 2K 144.5 / 151, 4K 245 / 289, 16K 892 / 876: neither wins everywhere, hence the wave count |

## The drafter's attention and top candidates, a post norm with the next quantize (phase K)

Measured on 2026-12-25 (UTC) on the same card, the same day as phase J, so plain runs compare token for token. Every
change to the target keeps the bits: scored logits after a 4K prompt (256 tokens, 16 rows a pass, 202,048 floats a row)
are byte-identical with and without NS_MG_PQ, every drafted run equals its plain run, and the plain runs equal phase
J's. The drafter's changes move only which drafts are offered.

- **The drafter's attention on the tensor cores (`ns_mg_df_attn_tc`, NS_MG_DF_TC=1, the default).** `df_attn_tc_k`
  keeps `df_attn_k`'s splits (256 context keys a split, the block's own rows last) and partials, with attn_tc_k's
  arithmetic: mma m16n8k16 on f16 queries and weights, f32 sums, the softmax in base 2, merged by attn_merge2_k. A warp
  takes 16 of a key head's queries (the drafter has 4 query heads a key head, so 4 block rows x 4 heads), a block 4
  warps, a tile of 64 keys and values in shared memory. After a 4K prompt (a 2,048-key window): 1.39 -> 0.28 ms a draft.
  The drafts kept were the same on every prompt checked (code 4K t=0: 206; prose 4K t=1: 150; code 16K t=1: 200; JSON
  t=0: 234); the drafts offered moved by 2.3% at most (995 -> 987, 1,639 -> 1,631, 1,033 -> 1,041, 702 -> 686).
- **The drafter's top candidates (`ns_mg_dtop`, NS_MG_DTOP=1, the default).** `ns_q35_dsp_topk`'s result (higher
  first, the lower index among equals) and the values beside it, so `pick` goes: each chunk of 128 logits' maximum,
  then a block a row finds the 16th largest maximum t, collects the values >= t from the chunks that reach it (each of
  the 16 best is one), and takes the 16 best of those in order (when more than 1,024 values reach t, a fallback takes
  them 1,024 at a time). 0.45 -> 0.09 ms a draft, the same candidates: the drafts made and kept are unchanged.
- **A post norm's launch also quantizes the next products' input (`ns_mg_post_rms_q`, NS_MG_PQ=1, the default with
  NS_MG_FUSE).** When the next products read the tile products' layout 2 (q/k/v/gate after the FFN's post norm, gate
  and up after the attention's), post_rms_k's sums run unchanged, the normed rows are staged in shared memory, and each
  warp quantizes chunks of 256 as `xq_fused_k` does (`xq_k<128>`'s bytes); blocks past the pass's rows zero the padded
  rows. x and both weight rows are loaded with y, one memory latency fewer. The fused SwiGLU and gate quantize read a
  lane's 8 values in two 16-byte loads. In a 16-row pass at 4K: post norms 1.98 -> 1.64 ms, separate quantizing 0.90
  -> 0.08, SwiGLU 0.84 -> 0.74, the gate 0.66 -> 0.45.

Where a tree+echo step goes (code, t=0, 256 tokens; ms on the GPU; phase J -> phase K; the drafted ids are the same in
both):

| | short prompt (187) | 4K | 16K |
|---|---|---|---|
| a step (host) | 68.4 -> 67.0 | 79.3 -> 75.9 | 89.6 -> 86.2 |
| a 16-row pass | 55.5 -> 55.2 | 63.9 -> 62.3 | 72.3 -> 71.2 |
| a 24-row pass | 63.2 -> 62.7 | 74.2 -> 72.5 | 90.2 -> 89.1 |
| a 32-row pass | 70.9 -> 69.6 | 86.3 -> 84.2 | 103.6 -> 100.8 |
| 16-row pass: gate and up | 21.9 -> 22.4 | 21.9 -> 21.9 | 21.5 -> 21.6 |
| 16-row pass: down | 11.6 -> 11.9 | 11.6 -> 11.6 | 11.5 -> 11.5 |
| 16-row pass: q, k, v, gate | 7.3 -> 7.4 | 7.4 -> 7.3 | 7.2 -> 7.2 |
| 16-row pass: attn_output | 4.0 -> 4.0 | 4.0 -> 4.0 | 3.9 -> 4.0 |
| 16-row pass: attention | 3.5 -> 3.6 | 11.7 -> 11.7 | 20.9 -> 21.1 |
| 16-row pass: output head | 1.9 -> 1.9 | 1.9 -> 1.9 | 1.9 -> 1.9 |
| 16-row pass: norms, quantizing, SwiGLU, gate | 4.8 -> 3.4 | 4.8 -> 3.3 | 4.8 -> 3.3 |
| the draft (16 rows) | 8.5 -> 8.0 | 9.4 -> 8.0 | 9.4 -> 8.0 |
| tok/s (speed tables below) | 68.6 -> 70.8 | 61.1 -> 62.7 | 52.3 -> 54.9 |

The products move with the clock under the power cap (the short prompt's ran about 2% slower in this run). Against
phase J's code with the same build and session, a step at 4K went 77.2 -> 75.9 ms.

Speed (256 tokens, edit 1,100; ctx 8192; seed 7; tok/s; 2026-12-25 UTC). Every drafted run's ids equal the plain run's,
and every plain run equals phase J's. "Phase J settings" is today's build with NS_MG_DF_TC=0 NS_MG_DTOP=0 NS_MG_PQ=0.

| prompt | t | plain | chain | tree+echo, phase J settings | tree+echo | phase J's tree+echo |
|---|---|---|---|---|---|---|
| code | 0 | 18.1 | 66.0 | 68.0 | **70.8** | 68.6 |
| code | 1 | 17.4 | 58.3 | 66.4 | **67.3** | 66.9 |
| prose | 0 | 17.4 | 43.5 | 47.3 | **47.8** | 47.2 |
| prose | 1 | 17.5 | 35.8 | 39.7 | **40.1** | 39.5 |
| json | 0 | 17.5 | 115.6 | 125.8 | **128.0** | 125.2 |
| json | 1 | 17.5 | 101.2 | 127.2 | **128.4** | 127.4 |
| edit | 0 | 17.1 | 121.5 | 225.7 | **228.4** | 224.4 |
| edit | 1 | 16.8 | 118.0 | 246.5 | **249.3** | 244.5 |

Long prompts (ctx 20480; L1 = 1,455 tokens, L4 = 4,066, L16 = 17,069; tok/s). The TCV columns run NS_MG_ATTN_TCV=1,
whose plain output differs from the default's; its drafted runs equal its own plain runs.

| prompt | t | plain | tree+echo, phase J settings | tree+echo | phase J's tree+echo | TCV plain | TCV tree+echo |
|---|---|---|---|---|---|---|---|
| L1code | 0 | 16.9 | | **77.0** | 75.3 | | |
| L1code | 1 | 17.0 | | **60.4** | 58.1 | | |
| L1prose | 0 | 17.1 | | **45.9** | 44.7 | | |
| L1prose | 1 | 17.1 | | **42.3** | 41.3 | | |
| L4code | 0 | 17.0 | 61.5 | **62.7** | 61.1 | 17.0 | 68.6 |
| L4code | 1 | 16.9 | 47.7 | **48.7** | 47.5 | 17.0 | 60.8 |
| L4prose | 0 | 16.9 | | **36.5** | 36.0 | | |
| L4prose | 1 | 16.8 | | **33.1** | 32.4 | | |
| L16code | 0 | 16.5 | 52.4 | **54.9** | 52.3 | 16.7 | 64.8 |
| L16code | 1 | 16.3 | 51.4 | **52.0** | 51.2 | 16.6 | 62.5 |
| L16prose | 0 | 16.4 | 35.5 | **36.2** | 35.4 | 16.7 | 39.4 |
| L16prose | 1 | 16.4 | 32.7 | **33.3** | 32.5 | 16.6 | 40.4 |

Peak VRAM during the tables: 14,694 MiB.

**NS_MG_ATTN_TCV=1 on today's tree (opt-in, unchanged default).** At 4K, code t=0 gives the same ids as the default, so
its gain there is the step's alone: a step 75.9 -> 71.0 ms, the 16-row pass's attention 11.7 -> 4.7. At 16K: a step
86.2 -> 73.6 ms, attention 21.1 -> 7.0. These TCV profiles ran after two others and their products read about 6%
slower, so the gain may be understated. Plain decoding (one row) barely moves (16.5 -> 16.7 tok/s at 16K). Scored
against references made the same day (256 tokens a prompt, 16 rows a pass):

| prompt | KL mean | KL max | top-1 the same | perplexity (default's) |
|---|---|---|---|---|
| code 1.5K | 0.00120 | 0.0269 | 99.2% | 1.1156 (1.1165) |
| code 4K | 0.00151 | 0.0508 | 99.6% | 1.1193 (1.1202) |
| code 16K | 0.00155 | 0.0213 | 98.4% | 1.1684 (1.1656) |
| prose 4K | 0.00400 | 0.0451 | 97.3% | 1.3309 (1.3313) |
| prose 16K | 0.00342 | 0.0457 | 96.1% | 1.3091 (1.3096) |

Tried and not kept:

- **The drafter's SwiGLU in the launch that quantizes its down product's input** (`fused_input`, as the target does).
  d.small 0.57 -> 0.58 ms, quantizing 0.26 -> 0.21, the down product 1.14 -> 1.12: a draft 7.98 -> 7.98 ms. Reverted.
- **A 16-column Q5_K one-column product** for the four Q5_K layers' q/k/v/o (a variant of `ns_nh_mmvq_one`): the same
  logits, 0.03 ms a pass (q/k/v/gate 7.265 -> 7.237, attn_output 4.015 -> 4.002). Not worth a change to a shared
  kernel. It also shows those matrices are cheap already, so Q5_K on the tile products (0.16 GB, 1.3% of a pass's
  bytes) was not built.
- **A drafter head over a prefix of the vocabulary.** The vocabulary isn't ordered by frequency: of 14,336 generated
  ids, 24.4% are past 16K, 15.0% past 32K, 6.0% past 64K and 1.5% past 131K. A prefix would lose drafts, and a gathered
  head costs VRAM. Not built.
- **CUDA graphs.** A pass's host time equals its GPU time (68.9 ms both): the passes aren't waiting on launches.

Measured, not changed: the fused q/k/v/gate products take 139 us a layer and attn_output 77 us in a 16-row pass,
about 190 GB/s, while the large matrices run at 290-370 GB/s (product bench, 16 rows: IQ3_S gate 163-198 us for
57 MB, the output head 2,048 us for 756 MB). A single attn_q (Q4_K, 15.3 MB) takes 54-57 us even at one row. The
fixed cost a launch, wave quantization and each block's re-read of x leave about 5 ms a pass. Its scheduling lives in
the tile products (`mq_blocks`, `mr_go`), now moving to museglimmer's silo; a change must keep v1_k's, mr_k's and
mq_k's splits giving the same bits.

## Contexts past the card (to 700K and beyond; 2026-12-26)

The model is trained to 1,048,576 tokens. Of its 52 layers, 39 attend over a 2,048-token window ring; only the 13 full
layers keep the whole context, 13 KB a token in all (9.5 GB at 716,800 tokens). The weights (11.5 GiB here with the
token table in host memory) and the drafter (1.45 GiB) leave room for about 70K tokens.

`long.rs` takes a session past that. It is on by itself when the sessions asked for more than the card holds
(`--ctx max`, or a context above the room the load reports), and NS_MG_LONG=1 or 0 forces it:

- **The full layers' caches grow with the session.** They start at NS_MG_KV_START (16,384 positions) and grow to the
  next multiple of 16,384, or less when that much would stream a layer and less would not. A grown cache is a new
  allocation with the positions so far copied in (rows are [kv head][cap][128] halves, so only the stride changes).
  The attention kernels index keys by absolute position and split them at absolute multiples of 512, so a session's
  bits do not depend on its caches' sizes.
- **When the card runs out of room** (less than NS_MG_LONG_RESERVE_MIB, 128, would stay free), **layers' matrices move
  to pinned host memory**, a layer at a time: odd layers from
  the top first, then the even ones, so a pass's copies overlap the resident layers between them. They stream through
  two VRAM slots, each layer copied into its slot on the copy lane while the layers before it run (a ticket for the
  slot's last reader, a ticket for the copy). The products read the same bytes at another address: the same bits. The
  norms stay on the card (a post norm reads the next layer's).
- **A new conversation gives the room back.** A reset or a restored checkpoint shrinks the caches to what it needs, and
  the streamed layers return to the card while there is room. A layer back on the card runs from views into its new buffer: the
  engine's own table keeps the load's addresses, freed when the layer left (the first install read them, 2026-12-26:
  HTTP 500 for a new conversation after a 116K one, fixed the same day). Each move is logged
  (`[museglimmer long: ...]`).
- Short verify passes (up to 32 rows) keep a partial result per split of 512 keys. Past about 240K positions the tree
  and the chained drafts are held to the rows the arena's 240 MB share holds (10 rows at 700K), and a prompt's short
  last chunk is read in passes of that many rows.
- Checkpoints (save, restore, copying a session) move contiguous runs of positions, not a row at a time: a 700K
  checkpoint (9.5 GB) is a few copies a head.

The cost is a little VRAM: each layer's matrices are an allocation of their own, and the rounding takes about 57 MB
(the load's plan reports room for 65,932 tokens against 70,343; a 63K prompt still runs with no layer streamed). NS_MG_LONG=0 gives the single slab and fixed caches back.

### Exactness

Token ids against the single slab (NS_MG_LONG=0), 256 tokens, `--ignore-eos`, seed 7, on a 9.0K-token prompt (Rust
sources) and the 17K-token code prompt, at temperature 0 and 1: 20 of 20 the same.

| run | how | vs |
|---|---|---|
| big | `--ctx 716800`: the long mode on by itself, caches from 16K, grown to 24K (the 17K prompt) | the slab, drafted |
| grow | NS_MG_LONG=1, NS_MG_KV_START=8192: caches grown 8K -> 16K -> 24K during the prompt | the slab, drafted |
| stream | as grow, with NS_MG_LONG_STREAM=26: half the layers streamed every pass | the slab, drafted |
| pstream | as stream, plain (`--no-mtp`, NS_MG_TILES_FROM=1) | the slab, plain |

The slab's drafted text is its plain text in all four as well. `spec-check` with 26 layers streamed and the caches
from 8K: 0 of 126 rows not bit for bit (2-row passes against one-token passes). Unit tests: the copy runs cover a span
and wrap in neither ring; the verify rows held past ~240K fit the attention's scratch.

### Speed

RTX A5000 laptop card (16 GB, PCIe 4.0 x8: ~11.5 GB/s from pinned memory), drafter on, temperature 0, seed 7,
reasoning strength low. "installed" is the program before this (6cf231d, one slab) at its card's `--ctx max:65536`;
"700K" is this one at `--ctx 716800`, the long mode on by itself.

| prompt | installed: load, prompt, writing | 700K: load, prompt, writing | layers streamed |
|---|---|---|---|
| 1.4K edit | 6.2 s, 774 tok/s, 186.9 tok/s | 6.1 s, 774 tok/s, 187.1 tok/s | 0 |
| 4.1K code | 6.2 s, 760 tok/s, 83.8 tok/s | 6.2 s, 758 tok/s, 83.4 tok/s | 0 |
| 17K code | 6.1 s, 729 tok/s, 65.4 tok/s | 6.2 s, 722 tok/s, 64.9 tok/s | 0 |
| 63K Rust sources | 6.1 s, 657 tok/s, 84.6 tok/s 6.1 s, 666 tok/s, 84.9 tok/s | 0 |
| 133K Rust sources | - | 572 tok/s (3.9 min), 27.3 tok/s | 7 (1.7 GiB a pass) |
| 263K Rust sources | - | 468 tok/s (9.4 min), 10.8 tok/s | 18 (3.9 GiB a pass) |
| 696K Rust sources | - | 286 tok/s (40.5 min), 6.0 tok/s | 41 (8.75 GiB a pass) |

The 133K and 263K runs grew their caches by half again (the first policy): the 263K one to 331,776 positions, about
four layers more streamed than it needed. Steps of 16,384 now hold that to about one. The first policy also streamed
3 layers at 63K (74.1 tok/s): growth past the card's room and the plan's whole 300 MB reserve asked of a card whose
first passes had taken part of it. The steps stop at what fits, and growth keeps NS_MG_LONG_RESERVE_MIB (128) free.

A pass's time past the card is the copies: each streamed layer is ~0.23 GB at ~11.5 GB/s, ~20 ms, and a 16-row verify
pass is ~55 ms of work on the card. Reading a prompt overlaps them (a 512-row chunk is ~0.7 s of products), so the
prompt rate falls with the attention's length, not with the streaming: about 1.33 ms a token plus 6.3 us a token of
context. Writing falls with the layers streamed. Plain decoding (no drafter) with 26 layers streamed wrote 2.1 tokens
a second against 17.

Pinned host memory: none until a conversation outgrows the card, then the streamed layers' matrices (about 0.23 GB a
layer). At 696K tokens that was 41 layers, 8.75 GiB, besides the token table's 0.76 GB (pinned as before). A server's
prompt cache keeps a checkpoint at a prompt's stops: at 700K one is 9.5 GB of host memory (or of `--cache-dir`), and
it saves a follow-up turn the 40 minutes.

The 696K run (the repo's Rust sources, a codename planted after the third file, 0.3% in): 41.3 minutes end to end, and
the answer gave the codename and what the last file does, both right. The 133K run did as well.

## On a 12 GB card (2026-12-30)

ISTA-DASLab's GSQ-RCO files on the RTX 5070 alone (11,772 MiB; `6be9126`'s kernels, the build `7cfc4cf`), the token table (bfloat16,
2.7 GB) in host memory. Greedy unless noted, 256 tokens, `--ignore-eos`, effort low; every figure the same within 1% in
two runs. Cards: `muse-glimmer-1.5-30b-gsq-iq2s-5070`, `muse-glimmer-1.5-30b-gsq-iq3xxs-5070`.

| | IQ2_S + DFlash2 | IQ3_XXS, no drafter |
|---|---|---|
| weights on the card | 8.48 GiB + 1.45 | 9.24 GiB |
| room for context | 14,249 tokens | 86,813 tokens |
| code, t=0 / t=1 | 102 / 84 tok/s | 45 |
| prose, t=0 / t=1 | 62 / 57 | 45 |
| JSON, t=0 / t=1 | 170 / 168 | 45 |
| after a 4,114-token prompt | 110 (read at 826) | |
| after a 12,067-token prompt | 79 (read at 812) | 43 (read at 747) |
| after a 43,149-token prompt | | 40 (read at 711) |
| peak VRAM | 11,569 MiB (14,000 context) | 11,261 MiB (65,536 context) |

- IQ2_S without the drafter writes 48 tok/s and has room for 148,568 tokens.
- Drafted greedy text equals the undrafted text of the same products (NS_MG_TILES_FROM=1) on the code and prose prompts.
- IQ3_XXS with the drafter does not load: at 512- and 256-row passes the arena does not fit, at 128, 64 and 32 it does and
  leaves no context (NS_MG_RESERVE_MIB=64).
- No comparison with llama.cpp's logits was made for these two files.

## The drafter's rows in checkpoints (2026-12-30)

A prompt-cache restore (and a copied session) used to give the DFlash2 drafter only its position: its keys and values
for the last 2,048 positions stayed whatever the session's buffers held, so its drafts were poor until the window
filled again. A checkpoint now also keeps the drafter's window (each of its 5 layers' keys and values for the last
2,048 positions, 20 KiB a position: 40 MiB a checkpoint) and the rows still waiting to go in; a restore writes them
back and a copied session copies them on the card. The fingerprint is `nsmuse-2`, so a process of the other form drops
the other's disk folder once and reads those prompts anew. Drafts never change the output: the same text either way.

Measured with test servers (`llm serve`, temperature 0, effort low): a 1.4K-token Python file and an edit request, 700
tokens written; then a short new chat, the same request again, a follow-up, another short chat and the follow-up again;
two rounds per program. Every reply was the same text on both programs.

| the edit's reply | before | after |
|---|---|---|
| prompt read fresh | 231-233 tok/s, drafts 684/975 | 231-232 tok/s, 684/975 |
| restored from the memory cache | 214-215 tok/s, 681/1060 | 230-233 tok/s, 684/975 |
| restored from the disk cache (a new server) | 157.5 tok/s, 644/1353 | 234.1 tok/s, 684/975 |

A restore now drafts exactly as the fresh read did. From memory the old program lost less because the session's
buffers still held the same conversation's rows past the short chat's few. Follow-ups (230 tokens, 92-93 tok/s) are the
same: the answer and the new turn they read fill the window anyway.

## Open

- Tool calls in Muse 1.5's `<atem:function_calls>` form are not parsed from the answer yet. The card says
  `tools: false`; the template renders tool definitions and past calls.
- The products are still most of a pass: about 47 of a 16-row pass's 55.2 ms at a short context (phase K). Q4_K on
  mr_k runs at the memory bound (~390 GB/s). The IQ3 types and IQ2_S run at 190-315 GB/s, held by their decoding
  under the 115 W cap. Each piece's integer scale step (four multiply-adds an mma) and the codebook's random-bank
  lookups are what is left. v1_k still leaves about 25 us a matrix against the one-column products at one row
  (plain decoding only).
- The verify attention runs at about a third of the card's FP32 rate at 16K keys. Its sums are fixed by `attn_k`'s
  bits: 128 multiply-adds a key, in order. Its dot loop already needs a shared-memory wavefront for every four
  multiply-adds (16 for 64 a step at four queries a warp), so a large gain needs another arrangement of the same sums.
- The draft takes about 8.0 ms, almost all products: gate and up 2.0, the head 1.9 (the target's output.weight, at the
  memory bound), down 1.1, q/k/v 0.7, the projection 0.6. Its small kernels and quantizing are 0.8 ms.
- The small kernels of a 16-row pass take about 3.3 ms: the post norms 1.6, SwiGLU 0.7, the gate 0.45 and the q/k
  norms 0.4. Most of that is launch and latency (16 blocks a norm).
- The small matrices' products (q/k/v/gate and attn_output, 11.3 ms of a 16-row pass) run at about 190 GB/s against
  290-370 for the large ones: about 5 ms a pass, in the tile products' scheduling (phase K).
- Past the card, writing is the copies: 41 streamed layers at 696K are 8.75 GiB a pass over a link that runs at x8
  (~11.5 GB/s), so 6 tokens a second with the drafter (2-ish plain). Larger verify trees past ~240K positions (more
  attention scratch) would spread a pass's copies over more tokens; so would a narrower card-side cache format.
- NS_MG_ATTN_TCV=1 is the default since 2026-12-26 (the user accepted its rounding: KL 0.0012 to 0.0040, top-1 the
  same 96.1-99.6%, phase K). It takes a 4K step 75.9 -> 71.0 ms and a 16K step 86.2 -> 73.6. NS_MG_ATTN_TCV=0 gives
  the earlier bits (attn_mq_k / attn_k); the tables above it ran with them.
