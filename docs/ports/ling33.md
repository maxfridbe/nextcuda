# Ling-3.3-flash (`bailingmoe3`) on one 16 GB card, 124 GB of RAM and a drive

Engine `llm/ling3` (the shared 3.x architecture `bailingmoe3`; this port runs 3.3's sparse form, `attention.indexer.kpool` > 0, and
refuses 3.0 - 3.2 files, whose full attention it was never checked on), kernels `kernels/llm/ling3`. Files:
`mrfakename/Ling-3.3-flash-abliterated-GGUF`, `Ling-3.3-flash-abliterated-IQ2_S` (4 shards, 159.2 GiB, 1,666 tensors).

# The specification (written before the port)

Sources: the GGUF headers; llama.cpp fork XylolabsInc, branch ling-3.3, 978f60c (`src/models/bailingmoe3.cpp`, `glm5-next.cpp`
`build_kpool_select`, `llama-memory-hybrid-idx.cpp`), read against inclusionAI's `modeling_bailing_moe_v3_3.py`. Nearest engines
here: `glm5next` (KDA, the pooled indexer, latent attention) and `deepseek41` (experts in VRAM, page-locked RAM and the file, the
host's int8 products). nextsycl's `llm/ling3` runs 3.1 (SYCL: not copied; its measurements used).

## The model

72 layers, hidden C = 4096, 64 heads, vocabulary 157,184 (gpt2 BPE, pre `bailingmoe2`, no BOS, eos `<|role_end|>` 156895). RMS
norms eps 1e-6. One residual stream: `x += attn(norm(x)); x += ffn(norm(x))`; `logits = output . norm(x)`.

**KDA** (63 layers: all but 7, 15, ..., 71). q, k, v = three products C -> 8192, each through a causal depthwise convolution of 4
taps, then SiLU; q and k L2-normed a head (eps 1e-6 inside the root). Decay a channel `exp(-5 sigmoid(a_h (f_a x + dt_bias)))`, beta a head
`sigmoid(W_beta x)`. Per head S [128 keys][128 values]: `S *= decay; S += beta k (v - k.S)^T; o = q.S`. Out
`W_o (rms_norm(o) w sigmoid(g_a x))`. The form is glm5next's with the gate's sign turned (its kernel is given `-a`) and full-rank
f_a / g_a. State a layer: 64 x 128 x 128 + 3 x 3 x 8192 floats (4.5 MB; 283 MB in all).

**CSA** (9 layers: 7, 15, ..., 71). `qr = rms_norm(q_a x) w` [1536]; `q = q_b qr` [64][128 | 64]; `kv_a x` = latent 512 | rope 64;
the latent rms-normed. A cache row = latent | rope(k_pe), 576 values; the query `[k_b[h] q_nope | rope(q_pe)]`; softmax over the keys kept
at 1/sqrt(192); the output the weighted latents (512) through v_b[h] [128], times `sigmoid(attn_gate x)` a head, then W_o.
- Rotary: base 2e7, 32 pairs. The file has `rope.dimension_sections` [8,12,12,0] (the vision model's M-RoPE): the converter stored the MLA's
  rotated dims as halves (pair i = values i, i + 32); the indexer's leading 64 dims are adjacent pairs. Text turns pair i by pos * base^(-i/32)
  either way.
- The indexer: per position a raw key `ik` and a gate `ig` (128 each). Four positions make a block when its last one is read: pooled = sum_j ik_j
  softmax_j(ig_j + ape_j) per channel, LayerNorm (weight, bias, eps 1e-6), rotary on the leading 64 dims at the block's first position.
  Queries `iq = rope(idx_q_b qr)` [32][128], weights `iw = proj x` [32]; score = sum_h max(iq_h . key, 0) iw_h over the blocks the row sees
  whole. A row reads its best 512 blocks (all of them while it sees at most 512) and the positions of its unfinished block.

**FFN**. Layers 0-3 dense SwiGLU 10,240. Layers 4-71: router (float32) p = sigmoid(logits); choice by p + bias, group-limited (8 groups of
64, a group's score the sum of its best two; the best 8 inside the best 4 groups); weights p / (sum + 1e-20) x 2.5; experts and one shared
expert of 1,280. Layers 64-71 clamp: `min(silu(g), 10) clamp(u, -10, 10)` (silu first, then the bound: not DeepSeek's form).

## Sizes

| part | type | GiB |
|---|---|---:|
| routed experts, 34,816 of 4.06 - 5.04 MB (mean 4.39 MB) | IQ2_XXS (39 layers whole), IQ2_S, IQ2_XS | 142.34 |
| dense on the card: 6 KDA matrices a layer, MLA, shared experts, head | Q8_0 | 15.35 |
| router, indexer, beta, norms | F32 | 0.89 |
| token table (RAM) | Q8_0 | 0.64 |

- A token reads 544 experts: 2.39 GB, and all the dense part.
- **The dense part alone does not fit the card** as stored. Two forms: `NS_LING3_DENSE=file` keeps the bits and streams the layers that do not
  fit from page-locked RAM each pass (parity); Q5_K (9.9 GiB) or Q4_K (8.1 GiB), made on the card at load, runs whole in VRAM.
- Cache a token of context: 9 x (576 halves + 32 floats of pooled key) = 11.5 KB.
- Experts: about 96 GiB page-locked (67%), a few GiB in VRAM, the rest in the file.
