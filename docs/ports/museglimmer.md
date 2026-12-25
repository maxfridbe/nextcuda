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

## Open

- Tool calls in Muse 1.5's `<atem:function_calls>` form are not parsed from the answer yet. The card says
  `tools: false`; the template renders tool definitions and past calls.
- The products are still most of a pass: about 64 of a 16-row pass's 80 ms at 4K (phase H). mq_k's weight loads are
  not overlapped with its decoding, and its kernels sit at the register cap. With the loads served from L1 an IQ3_S
  gate takes a third less (299 -> 196 us at one row), which bounds what a tile kernel that keeps its loads in flight
  could gain with the same arithmetic. kmm_k, which stages the weights in a pipeline, is twice as slow at these
  sizes. v1_k still leaves about 25 us a matrix against the one-column products at one row.
- NS_MG_ATTN_TCV=1 could become the default if its rounding (KL 0.0015 to 0.0036) is acceptable.
