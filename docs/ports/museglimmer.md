# Muse Glimmer 1.5 30B on nextcuda (`llm/museglimmer`)

Meta's dense Muse Glimmer 1.5 (llama.cpp's `muse-glimmer`, src/models/muse-glimmer.cpp) with its DFlash2 drafter
(llama.cpp's `dflash`, src/models/dflash.cpp and dflash2.cpp, plus the greedy lattice walk in common/speculative.cpp).
One card holds both: unsloth's UD-IQ3_XXS (13.1 GB) and `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (1.9 GB), about 70K
tokens of context beside them. Card: model-cards/llm/muse-glimmer-1.5-30b-iq3xxs-16g.yml (not installed).

Phase A of the port (2026-12-24, branch muse-port): plain decode and prompt passes matched against llama.cpp, the
drafter's chain exact, the speed table below. The later phases (a tree of up to 32 drafts verified in one pass with
sampling-exact acceptance, prompt-lookup candidates, a cheaper multi-row verify) build on the hooks listed at the end.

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

## Hooks for the tree (later phases)

- `ns_mg_attn` takes per-row positions (`rpos`) and a mask over the pass's own rows (bit j: row j, up to 32 rows). The
  pass's keys go in slots p0..p0+T-1, so a tree's nodes are stored in order and each sees only its ancestors.
- `ns_mg_qk_norm_rope` takes a position array (depth-based positions).
- `ns_mg_kv_keep` moves the accepted path's slots p0+src[i] to p0+i: the compaction after a tree verify. It is bound in
  ffi.rs and not used yet.
- `Muse::pass` takes `TreeRows { pos, mask }` and keeps the pass's [rows][vocab] logits in the arena before any copy,
  for an acceptance kernel on the GPU (min(1, p/q) over the full logits).
- The drafter's walk keeps every row's 16 candidates and their logits, which is the lattice the tree planner reads.

## Open

- Tool calls in Muse 1.5's `<atem:function_calls>` form are not parsed from the answer yet. The card says
  `tools: false`; the template renders tool definitions and past calls.
- The prompt products for Q5_K, and a split attention for long prompts.
