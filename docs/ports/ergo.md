# Amazon Ergo (arch `ergo`, 1.1T MoE)

Read from transformers `models/ergo/modeling_ergo.py` (the reference), llama.cpp `src/models/ergo.cpp` and
`conversion/ergo.py` (what the GGUF holds), and the GGUF's own header, 2026-12-12. Where they differ in form, the GGUF
form below is what the engine runs.

## Forward pass

d 8192, 64 layers, 64 query heads of 128, 8 key/value heads, 256 experts of 4096 (8 a token), shared expert 8192, dense
layer 0 of 32768, vocabulary 262144, eps 1e-12 everywhere. `rms(x, w) = w * x / sqrt(mean(x^2) + eps)`, no mean
subtraction, no bias anywhere but the router's selection bias. All float32 but the products' weights.

```text
h = token_embd[token]                                  # no embedding scale
for l in 0..64:
    a  = rms(h, attn_norm)
    q | k | v = split(attn_qkv . a, 8192 | 1024 | 1024)     # in that order, one fused matrix [10240 x 8192]
    q  = rms(q per head of 128, attn_q_norm)           # one 128-wide weight shared by the heads
    k  = rms(k per head of 128, attn_k_norm)           # v has no norm
    if (l + 1) % 4 != 0:  q, k = rope(q), rope(k)      # sliding layers only; global layers have NO positions
    o  = softmax(q . k^T / sqrt(128) + mask) . v       # each kv head serves 8 query heads
    a  = attn_output . o
    f  = rms(a, post_attention_norm) + attn_resid_scale * h          # elementwise scales
    n  = rms(f, ffn_norm)
    if l == 0:
        m = ffn_down . relu(ffn_up . n)^2
    else:
        p   = sigmoid(ffn_gate_inp . n)                              # [256]
        S   = top 8 of (p + exp_probs_b)                             # the bias selects only
        w_e = p_e / sum(p over S) * 2.8284271                        # weights from the UNbiased p
        m   = sum over e in S of w_e * rms(down_e . relu(up_e . n)^2, ffn_post_exp_norm[e])
            + rms(ffn_down_shexp . relu(ffn_up_shexp . n)^2, ffn_post_shexp_norm)
    h = rms(m, post_ffw_norm) + ffn_resid_scale * f
logits = output . rms(h, output_norm)                  # output is not tied to token_embd
```

- **Each expert's output is normalized on its own, before its weight**: experts cannot be summed first. The norm is the
  RMS over the expert's full 8192 outputs, then its own 8192-wide row of `ffn_post_exp_norm`.
- Sliding layers (l % 4 != 3): window 512 counting the token itself: position p sees keys `p-511 ..= p`
  (llama.cpp LLAMA_SWA_TYPE_STANDARD masks when p1 - p0 >= 512; transformers the same).
- Rope: theta 1e6, all 128 dims, **interleaved pairs** (x[2i], x[2i+1]), angle `pos * theta^(-2i/128)`:
  (a, b) -> (a cos - b sin, a sin + b cos). ggml's plain rope (LLAMA_ROPE_TYPE_NORM), not NEOX. The converter does not
  permute. transformers computes the angles in float64; float32 loses phase at long positions: tabulate from f64.
- Residual gate: the reference has `out = sigmoid(w) * norm_out + sqrt(1 + sigmoid(w)) * exp(-softplus(w)/2) * residual`.
  In the GGUF `sigmoid(w)` is already multiplied into the two post norms' weights, and the residual factor is the
  `*_resid_scale` tensor. Nothing else is to be applied.
- `global_attention_scale` (checkpoints with an extended context): the converter refuses such checkpoints, so this GGUF
  has none.
- top 8 of 256: ties do not matter in practice; the order of the 8 does not change the sum beyond rounding.
- The reference clamps nothing; llama.cpp clamps the weight sum at 6.1e-5 (never reached in practice).
- relu^2 of the shared / routed up products can pass 65504: keep it float32 (or bf16), never fp16.

## DSpark taps
The draft model (`dflash`, 5 layers, block 8) reads the hidden rows after target layers [2, 17, 32, 47, 62]: whether "after
layer k" is `h` leaving layer k or entering it, and the rest of its graph, is agent draft's part of this file to confirm.
The engine offers `h` leaving any listed layer, before the output norm.

## Tensors (GGUF dims, fastest first: [inputs, outputs])

| tensor | dims | type | bytes |
|---|---|---|---|
| token_embd.weight | 8192, 262144 | Q8_0 | 2,281,701,376 |
| output.weight | 8192, 262144 | Q8_0 | 2,281,701,376 |
| output_norm.weight | 8192 | F32 | |
| blk.L.attn_qkv.weight | 8192, 10240 | Q8_0 | 89,128,960 |
| blk.L.attn_output.weight | 8192, 8192 | Q8_0 | 71,303,168 |
| blk.L.attn_norm / post_attention_norm / attn_resid_scale .weight | 8192 | F32 | |
| blk.L.attn_q_norm / attn_k_norm .weight | 128 | F32 | |
| blk.L.ffn_norm / post_ffw_norm / ffn_resid_scale .weight | 8192 | F32 | |
| blk.0.ffn_up / ffn_down .weight | 8192, 32768 / 32768, 8192 | Q8_0 | 285,212,672 each |
| blk.L.ffn_gate_inp.weight (L >= 1, as all below) | 8192, 256 | F32 | 8,388,608 |
| blk.L.exp_probs_b.bias | 256 | F32 | |
| blk.L.ffn_up_exps.weight | 8192, 4096, 256 | IQ1_M (29); L 1-3, 62-63: IQ2_XXS (16) | 7,340,032 / 8,650,752 an expert |
| blk.L.ffn_down_exps.weight | 4096, 8192, 256 | IQ2_XXS | 8,650,752 an expert |
| blk.L.ffn_post_exp_norm.weight | 8192, 256 | F32 | 8,388,608 |
| blk.L.ffn_up_shexp / ffn_down_shexp .weight | 8192, 8192 | Q8_0 | 71,303,168 each |
| blk.L.ffn_post_shexp_norm.weight | 8192 | F32 | |

Layers 1-8 read from shard 1; the types of 62-63 are from the model card until shard 7 arrives. IQ1_M block: 56 bytes for
256 values; IQ2_XXS: 66. Expert e of a tensor is contiguous at `offset + e * stride`; experts are not aligned to 4096 in
the file (tensor offsets are multiples of 32), so O_DIRECT reads need a head and tail of slack.

Sums: an expert 15,990,784 bytes (17,301,504 in the five IQ2_XXS layers); 504 expert uses a token = 8.11 GB; all experts
about 260 GB. Dense part of a layer 303.0 MB of Q8_0 + 16.8 MB of F32 (router, expert norms), x 63 =
20.2 GB; layer 0 730.9 MB; output 2.28 GB; embeddings (host) 2.28 GB. The GPU's part is **23.2 GB at Q8_0: it does not
fit 16 GB**, at 4.5 bits a weight about 12.9 GB.

## Tokenizer and chat
`tokenizer.ggml.model = llama` (sentencepiece with scores and byte tokens `<0xNN>`), no BOS added, no space prefix, spaces
as U+2581. End of turn 248 = `<ctrl100>`. Format: `Label<ctrl0>text<ctrl100>` joined by newlines, labels System / User /
Assistant / CodeExecutor; an assistant turn is `<ctrl1>reasoning<ctrl2>answer` then `<ctrl3>{"name":..,"arguments":..}<ctrl4>`
a tool call. Without a system turn the template writes its default one. Prompt end: `\nAssistant<ctrl0><ctrl1>`, plus
`<ctrl2>` with reasoning off. Tools: JSON list at the end of the first system turn. `<ctrl0>` = 7 ... `<ctrl98>` = 105,
`<ctrl99>` = 247, `<ctrl100>` = 248.

## The second file: E100
`Ergo-E100-IQ1_S` (a pruned copy used to bring the engine up; 106 GB in 3 shards) has the same graph, tokenizer and template with
100 experts a layer: routers 8192 x 100, biases 100, expert norms 8192 x 100, both expert matrices IQ1_S (6,553,600 bytes
each, 13.1 MB an expert, 76.9 GiB in all), `token_embd` and `output` Q6_K (1.76 GB each), the rest as above. The engine takes the
experts' count and types of each layer from the tensors, not from the metadata.

## How the engine runs it (`llm/ergo`)
- **Dense matrices** on the card, as stored or requantized on the GPU while loading (`NS_ERGO_DENSE`, weighted by the file's
  importance matrix); what finds no room stays in pinned host memory and is read over PCIe. The routed experts are never changed.
- **Experts** in the store (`src/store.rs`): the hottest in VRAM, the next in RAM, the rest read from the file when routed to.
- **Short passes** (up to 8 rows: decoding, drafts): the router's scores and the rows go to the host, then the GPU computes the
  shared expert and the experts in VRAM while the CPU multiplies those in RAM where they are (`src/cpu`). With `NS_ERGO_SPLIT=1`
  a cost model timed at load sends some of the RAM's experts over PCIe instead, and one a layer may stay in VRAM in place of a colder
  one (`NS_ERGO_KEEP`). The next layer's router, run on this layer's rows, names experts to read early (`NS_ERGO_AHEAD`): a guess
  never changes a result.
- **Long passes** (prompts): every layer goes over the whole group of rows (`NS_ERGO_GROUP`) before the next one starts, so an
  expert is read and copied up once for all of them; the GPU makes all products.
- **Caches**: half precision by default; a global layer has a row for every position, a sliding one a ring of window + chunk + 64.
  `NS_ERGO_KV` stores the global layers' (and the drafter's) rows smaller, the sliding ones stay half: q8 (q8_0), turbo6 / 5 / 4 / 3
  (a fixed random sign flip and Walsh-Hadamard rotation of each row, every coordinate one of 64 / 32 / 16 / 8 Lloyd-Max points for a
  coordinate of a random unit vector, one float that keeps the row's norm; the queries turn the same way, the weighted values turn
  back), or kXvY for keys and values apart. Quantized keys are stored less the mean of the conversation's first pass (softmax does not
  see a constant logit; it halves the keys' error, Ergo's no-rope keys being 53-76 % mean). `NS_ERGO_KV_DRAFT` sets the drafter's
  apart (its half cache is 40 KiB a token). See `~/models/nextcuda/ergo/KV.md` on the build machine for the measurements.
- **Dense matrices without room** (`NS_ERGO_HOST_SMALL=1`): made Q4_K all the same and kept in pinned memory, half the PCIe bytes of
  keeping the file's Q8_0; with a long context's caches this is most of the speed back (q8 at 32K: 1.64 -> 2.09 tok/s).
- **Drafts**: the DSpark drafter (`src/dspark.rs`, made Q4_K at load) proposes up to 7 tokens, cut where its own confidence falls
  under `NS_ERGO_DRAFT_FLOOR`; one pass verifies them and the sampler picks every token from the model's logits.
- **RAM**: the experts' cache is page-locked, at most 70.6 % of the machine's RAM and 26 GiB less than what is available, and it pauses
  while tasks stall for memory: a load waits up to 30 s, then starts with what it has and gets the rest in the background. With 111 of 125 GiB page-locked the whole machine stalled while `MemAvailable`
  still said 10 GiB; with 88 GiB of ordinary memory it stalled too (that mode takes 60 % at most).

## Checked against llama.cpp
llama.cpp PR #33485 at a pinned commit (`reference/ergo`), the same file on both sides.
- **The graph, layer by layer** (E100, 17 tokens, every layer started from llama.cpp's rows): median relative error of a row 1.7e-5 at
  the experts' input, 1.1e-5 in the router's weights, 3.3e-4 in the shared expert, 6.1e-3 in the routed experts.
- **Who is right where the routed experts differ** (`ergo --exact`): against float64 sums of the stored weights, llama.cpp is up to
  12 % off in the last layers: single inputs there are 57 to 79 times the RMS, and it rounds 256 values with one 8-bit scale. The
  card's products here take the rows and the middle vector in two 8-bit parts (`ns_llm_ergo_parts`: the block sums, kept in 16
  bits, corrected in the second), the CPU's a second part where a block loses much. The unpruned file, six rows a layer, % off:

| layer | llama.cpp | the CPU's products | the card's |
|---|---|---|---|
| 63 | 1.3 - 4.9 | 0.22 - 0.92 | 0.007 - 0.035 |
| 62 | 1.4 - 7.4 | 0.20 - 0.58 | 0.010 - 0.019 |
| 61 | 1.2 - 1.9 | 0.21 - 0.40 | 0.008 - 0.025 |
| 59 | 1.1 - 3.0 | 0.20 - 0.87 | 0.003 - 0.046 |
| 50 (five rows) | 0.3 - 1.1 | 0.10 - 0.29 | 0.003 - 0.023 |
| 30 | 0.4 - 0.7 | 0.27 - 0.45 | 0.001 - 0.002 |
| 10 | 0.2 - 0.4 | 0.10 - 0.41 | under 0.001 |

  The sixth row of layer 50 is 5 % off on both our paths for another reason: the eighth expert is ahead of the ninth by 1e-5 there
  (by 4e-4 to 8e-3 in the other rows), and our float32 router takes the other one. llama.cpp takes the float64 sum's.
- **Top tokens**: E100, 208 generated tokens over five prompts, teacher-forced: 196 the same, the other 12 where llama.cpp's two best
  are 0.00 to 1.09 logits apart. On prompt rows llama.cpp agrees with itself in 91 to 92 % when two layers move between CPU
  and GPU. The whole file, 1025 rows of an encyclopedia text, our dense part at Q4_K: 980 the same (95.6 %).

## What the Q4_K dense part costs
Every routed expert is used as it is in the file. The unpruned file, 2047 positions a text, against our own run with the dense part as stored (Q8_0):

| dense part | text | perplexity | top token the same | KL |
|---|---|---|---|---|
| as stored | wikitext | 2.041 | | |
| Q4_K | wikitext | 2.057 | 95.3 % | 0.029 |
| as stored | code | 2.257 | | |
| Q4_K | code | 2.306 | 95.7 % | 0.018 |

Q5_K for attn_output gave no clear gain (measured before the card's experts were exact: wikitext 2.060 against 2.056, code 2.305
against 2.314). Two identical runs of the decode path differ by up to 0.013 nats a token on 511 positions (which experts are in
VRAM differs, and the card and the CPU round differently), so smaller differences between settings say nothing.

The pruned E100 has perplexity 10.0 on the same wikitext.

On a chat answer it costs more. The 103 positions of one answer (`core/early/`), against llama.cpp on the same file, two runs each:

| dense part | top token as llama.cpp's | KL from llama.cpp |
|---|---|---|
| as stored | 100, 100 of 103 | 0.020, 0.028 |
| Q4_K (the default) | 94, 95 of 103 | 0.083, 0.084 |

One short text, so a hint of the size only. The dense part as stored is 21.6 GiB and does not fit a 16 GB card.

## Speed
One RTX A5000 Laptop (16 GB, PCIe 4 at about 10 GB/s an expert), 7 cores with AVX-512, 125 GiB of RAM, one NVMe drive (6.7 GB/s cool,
about 3.2 throttled). The unpruned file, Q4_K dense, 88 GiB of experts in RAM, a context of 4096, greedy.

| same 300 tokens forced, 1 token a pass, no drafts | tok/s, two runs | ms a token | of them waiting for the drive |
|---|---|---|---|
| the CPU multiplies every expert in RAM | 2.17, 1.98 | 483 | 90 |
| shared with the card, with its VRAM cache | 2.20, 2.07 | 468 | 152 |

Sharing shortens the step by a fifth, but the reads no longer hide behind it: 3 % in all, within the noise.

| `nextcuda llm generate`, 200 tokens | prose, two runs | code |
|---|---|---|
| shared + VRAM cache | 2.50, 2.16 | 1.74 |
| shared + VRAM cache + drafter | 2.34, 1.86 | 1.94 |
| drafter (the default) | 2.10, 2.18 | 2.00 |

- A run's text differs from its repeat's, even greedily (where an expert is decides who rounds its product), and so do the experts it
  needs: differences of 10 % between single runs say nothing.
- **Where a token's time goes** (the default without drafts): 350 ms the CPU's products, 90 waiting for the drive, 27 the routers and
  attention. 504 experts a token, 8.1 GB of weights; 93 % are in RAM, 6 % come from the drive (1.1 GB, the early reads among them).
- **Drafts**: taken in turns of 8 tokens along one answer, with the drafter loaded in both, +6 % on prose, +8 % chat, +13 % reasoning,
  +16 % code.
- **Look-ahead** of one layer: 5 % on prose, 9 % on code, measured the same way (with sharing on).
- **Prompts** of 60 to 120 tokens are read at 3 to 5 tok/s (the drive), 1025 tokens at 16.7 tok/s: each expert is read once for all
  rows. The first word of an answer comes after 12 to 22 s.
- **llama.cpp** on the same file and machine: 0.72 tok/s with the GPU, 0.42 without (24 tokens after a 17-token prompt, 7 threads, its
  page cache still warming: a longer run would be faster).
- **A long answer** with the defaults: 900 tokens at 2.19 tok/s (165 of 174 drafts taken), the first after 22 s; the drive went from 53
  to at most 77 C, tasks waited for memory at most 0.14 % of the time, 32 GiB of RAM stayed available. An earlier build with sharing
  on, no drafts and no look-ahead made 900 tokens at 2.50 tok/s. One run each, not back to back: whether sharing wins on long
  answers is open.
