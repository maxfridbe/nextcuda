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

## The engine (llm/ling3)

- Dense part on the card, made at load: Q5_K by default (`NS_LING3_DENSE`), 10.4 GiB. ~800 expert slots of VRAM (about 630 with the drafter), filled by a decayed count of each expert's uses
  (half-life 12 steps); the prompt's work memory is lent to them between prompts. RAM: page-locked slots in three sizes, least recently used out. The rest from the file with O_DIRECT, 16 readers.
- The card's expert products are the host's bit for bit (int8 activations in two parts; sums in a fixed order for a few rows, in int64 fixed point for prompts), so where an expert is
  multiplied never changes a token.
- A decode step: the card's half-layer, the router's scores to the host, the experts in VRAM on the card and the others by the CPU (AVX-512 VNNI / VBMI) at once; the next layer's router on this
  layer's input guesses what to read ahead (78% right); reads run beside the products.
- Prompts: up to 4,096 rows a layer at a time; experts cross in groups and are multiplied on the tensor cores (`silo/q8mm.cu`, 3.3-4.4 TMAC/s against 1.55), light ones by the CPU meanwhile.
- **DSpark** (`draft.rs`, `NS_LING3_DRAFT=FILE`): three MLA + MoE layers, context from the inputs of layers 56, 64, 72 through `fc`; a block of the last token and four masks, not causal inside, 2,048 positions of
  window; a Markov term a token; `conf` cuts the block where all drafts together fall below 40%. Its Q4_K / Q6_K experts are the host's (3.3 GiB). The checked rows have the bits they have alone:
  the text is plain decode's.
- After a restored checkpoint the drafter's window starts empty and fills as the text goes on (fewer drafts kept at first; not measured).

## Checks

| what | result |
|---|---|
| experts: host, card, silo; five type pairs, 101 uses | the same bits |
| `ling rows`: passes of 2-6 rows, some taken back, a checkpoint restored, the prompt read again, at 41 and 2,100 tokens, one unit and two | 24 of 24 the same bits |
| teacher-forced layers against llama.cpp (817 tokens) | each layer 0.2-1.2% rms off, 7.95-7.99 of 8 experts the same |
| logits against llama.cpp's on the same card, file's own Q8_0 (chat form 838 / prose 817 / code) | KL 0.188 / 0.048 / 0.047; llama.cpp's CPU against its GPU: 0.176 / 0.045 / - |
| ... Q5_K dense (default) | 0.194 / 0.059 / 0.059; all 2,300 rows 0.108 against 0.098 for the file's bits |
| ... Q4_K dense | 0.277 / 0.082 / 0.074; all 0.150 |
| past 2,048 tokens (3,056) | KL 0.16, the same before and after |
| ids over cache sizes, copy shares, drafts, threads, prompt CPU shares | the same |

Which matrices mind Q4_K (the others Q5_K; KL against the file's bits, +-0.006; all Q5_K 0.110, all Q4_K 0.145): the head 0.112, shared and dense FFN 0.112, KDA gates 0.115, q/k/v 0.117, attn_output 0.126.

## Second profile (2026-12-28): what the first missed

The first one timed long prompts and steady decode, not a chat's turns. Same bits in all of it (`ling rows` 24 of 24 with the copies on; ids the same in every `ling ab` cell).

| what | before | after |
|---|---:|---:|
| after a reply: the drafter's guess past `<|role_end|>` was kept, so the session was no start of the next turn's conversation and all of it was read again (161 tokens); drafts now end at the file's eos / eot / eom | 11.4 s | 0.3 s |
| a prompt of 160 tokens: from 128 rows on, every uncached expert of the next layer was read ahead (now from 1,536) | 15 tok/s | 39 |
| ... of 300 | 26 | 46 |
| ... of 600 / 1,200 / 2,000 (2,000 keeps reading ahead) | 47 / 75 / 114 | 53-68 / 76-82 / 114 |
| drafted decode, three chats again and again: two guesses a layer copied to the card *after* the host's products and its outputs' copy (`NS_LING3_PUSH`) | 13.71 | 15.22 |
| ... ten other texts, two rounds (1 / 2 / 3 / 4 copies tried on one set or the other: 2 is best) | 14.49 | 14.99 |

The five prompts of "Speed" below again, rounds 2 and 3: 11.72 / 10.73 / 11.98 / 11.65 / 10.77 tok/s, all five 11.35 (10.98 before); prompts 140 and 163 tok/s; the ids of before.

Copies ahead had been dropped (+6 to +37 ms): they were started while the host read RAM, and its outputs queued behind them on the link (PCIe 4 x8, 0.34 ms an expert).
Not kept: a short prompt's experts left in RAM's cache (no gain below 600 rows, slower above). A step by kind, the card waited for: KDA 28.2 ms, sparse attention 2.4, dense layers 1.0, routed layers 66.6.

## Tried and not kept

| | |
|---|---|
| guessed experts copied to the card while the host multiplies | +6 to +37 ms a step (after it: kept, above) |
| a share of the host's experts over PCIe | no gain at 0.15, +32% time at 0.4: a copy reads the same RAM the CPU does |
| two units of draft rows one layer apart (bloomery's scheme; `NS_LING3_UNITS=1`) | +5% cold, -8% warm |
| a thread a core that stays awake | +3% cold, -4% warm |
| no barrier between an expert's three products | 0 to -3% |
| read-ahead only of heavy guesses | under 1% |
| joined KDA products | half the VRAM rate |

The CPU's products run at 95-98% of what this RAM gives plain reads (40-41 GB/s; `ram_rate`): only fewer bytes a token help. **Compare in turns** (`ling ab`): after five minutes the CPU falls from 4.4 to 1.2-3.2 GHz.

## Speed (deepthought: RTX A5000 Laptop 16 GB, Xeon W-11955M, RAM read at 40 GB/s, 94 GiB page-locked)

128 greedy tokens a prompt, a warm machine, rounds 2 and 3 of `ling bench` (they agree within 1%; round 1 up to 6% faster). llama.cpp: the XylolabsInc fork 978f60c at the best of ~25 settings.

| prompt | plain | drafts | drafts, Q4_K dense | llama.cpp, best |
|---|---:|---:|---:|---:|
| chat, 39 tokens | 10.65 | 11.27 | 12.42 | 4.55 |
| code, 49 | 9.32 | 10.43 | 12.43 | 4.92 |
| list, 43 | 10.05 | 11.63 | 12.00 | 5.08 |
| after 2,670 tokens | 9.39 | 11.26 | 12.39 | 1.87 (its prompt settings) |
| after 10,946 tokens | 9.52 | 10.41 | 10.66 | 2.07 (its prompt settings) |
| all five | 9.76 | **10.98** | 11.94 | |
| 2,670 tokens read | 133 (cold 141) | 132 | 134 | 89 |
| 10,946 tokens read | 154 (cold 164) | 154 | 155 | 128 |

- `ling ab`, the same chats again and again in one load (their experts in RAM by then): drafts 12.92 against 10.45. A new text's experts come from the drive first.
- A step of one row, 102 ms: the card before the routing 36, the host's experts 55 (1.27 GB), store 2, launches 1.5, head 1.2. A row more costs ~50 ms.
- 101 GiB page-locked instead of 94: +2.5-3%.
- Lossy, off by default (1,152 greedy tokens followed; Q5_K against the file's Q8_0 dense part agrees on 94.1%, Q4_K on 92.5%; the speeds are of runs one after the other, exact 10.4-10.7):
  `NS_LING3_SKIP_FILE=0.1` 95.5%, 11.4 tok/s; `0.2` 94.4%, 11.6; with `SKIP_RAM` 0.05 95.5%, 11.1; 0.08 93.0%, 12.3; 0.1 (file 0.2) 90.1%, 13.9.

## Not done

Pictures (the projector), a gate baseline, `llm spec-check`, contexts past 11K tokens, the drafter after a restored checkpoint, sampling at a temperature with drafts.
