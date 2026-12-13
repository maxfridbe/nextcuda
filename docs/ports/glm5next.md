# GLM-5.3-Flash (glm5-next) on one 16 GB card and 124 GB of RAM

A port of nextsycl's `llm/glm5next` (Intel, SYCL) to CUDA: the whole model, all 288 experts of every layer, none skipped,
substituted or pruned, in the file's own bits. It answers at 15 to 20 tokens a second on a laptop.

First the record: what was built and **measured** (RTX A5000 Laptop 16 GB on PCIe 4 at 12.5 GB/s, 7 cores with AVX-512
VNNI/VBMI, 124 GB of DDR4-3200). Then the plan it started from, whose speeds were calculated.

# The record

## How it runs

- Every routed expert lies in page-locked RAM (81.6 GiB with the draft block's). The load reads them in 25 s and is done in
  31 s. If that would leave less than 12 GiB of RAM free, it refuses and says the numbers.
- VRAM holds everything else and copies of the experts wanted most lately (a use counts half after 12 tokens): 786 of
  12384 with a context of 16384.
- **An answer's token**: about 3.2 of a layer's 8 experts are found in VRAM. One of the missing crosses PCIe and is multiplied on the card;
  the CPU multiplies the other 4 meanwhile. While the card does attention, idle cores read two experts ahead that the next layer's router will probably pick.
- **Drafts**: the file's own draft block proposes up to 2 tokens, each only when it gives them 0.7 or more; the model checks them in one pass.
- **A prompt** goes layer by layer in groups of up to 4096 tokens, so an expert crosses at most once a layer and a group. The CPU
  takes the experts that few tokens want, as many as it can do while the others cross.

## Is it right?

Against llama.cpp (commit 6790357d4) with the same weights, every position of the text. The last column is llama.cpp against itself with
24 layers on the card and batches of 128, instead of all layers and 512: what two correct programs differ by.

| Text | Positions | KL, mean | Same top token | llama.cpp against itself |
|---|---|---|---|---|
| Encyclopedia | 1045 | 0.0082 | 96.8 % | 0.0072, 97.0 % |
| Chat | 579 | 0.0196 | 94.1 % | 0.0255, 93.1 % |
| Code | 844 | 0.137 | 88.0 % | 0.151, 87.0 % |
| Technical text | 4181 | 0.0183 | 94.0 % | 0.0195, 93.7 % |

- The fourth text is long enough for the attention's indexer (it chooses among the tokens once there are more than 2048).
- On the encyclopedia the difference was 0.0070 before the last speed work and 0.0082 after it. Only roundings changed; this model
  magnifies them: one unit in the last place in layer 0 becomes about 1 in a logit at the end.
- So **two identical greedy requests may be answered in different words**: where an expert is at that moment decides who rounds its product.
- Passes of 2 to 6 tokens and every rollback give the same bits as single tokens, from position 40 and from 2100 (with no
  expert moving, products a row at a time, the draft block off).
- 28 kernel checks against plain definitions in double precision pass.

## Speed

### Answers

Five real answers (facts, two chats, code, arithmetic), greedy, context 16384, the settings taking turns of 16 tokens along the same answers.

| tok/s, two runs each | experts in VRAM | no drafts | up to 1 draft | up to 2 (the default) |
|---|---|---|---|---|
| the file's own bits (the default) | 786 | 15.10, 15.14 | 17.74, 17.80 | **18.02, 18.12** |
| dense part in Q5_K | 1110 | 17.03, 17.07 | 19.71, 19.78 | 19.80, 19.85 |
| dense part in Q4_K (one run, with less room for experts) | 1091 | 17.82 | 20.12 | 19.71 |

Single turns range from 14 to 26 tok/s, by how well the text can be guessed; 86 to 93 % of the drafts were right.

- The file's own bits are the default. Fewer bits for the dense part (`NS_GLM_DENSE`) make room for more experts, and other numbers (measured before the last speed work, which moved the file's own row to 0.0082 / 0.0196 / 0.137):

| Dense part | KL encyclopedia / chat / code |
|---|---|
| as in the file | 0.0070 / 0.020 / 0.127 |
| Q5_K | 0.013 / 0.035 / 0.199 |
| Q4_K | 0.026 / 0.056 / 0.344 |

  With drafts Q4_K was no faster than Q5_K beyond the spread (20.1 and 19.7 against 19.9 and 19.2 tok/s in runs with the same room), at about twice the difference: Q5_K is the one to take.
- Sampled at the server's default (temperature 1.0, top-p 0.95) 83 to 89 % of the drafts are right, and an answer is 3 to 7 % slower than a greedy one.
- **Where a token's 66 ms go**, without drafts: 37 the experts, 23 waiting for the card, 6 the rest.
- **The ceiling** (calculated from those rates): with the experts alone, and nothing else taking time, about 25 tok/s. RAM delivers 40 GB/s, PCIe and RAM together 38.
  30 tok/s is out of reach on this machine with every expert kept and the file's bits.

### Prompts

| Tokens | 55 | 579 | 1045 | 4181 | 10268 |
|---|---|---|---|---|---|
| tok/s, draft block off | 40 | 147 | 183 | 233 | 231 |
| tok/s, draft block on (the default) | 39 | 134 | | 225 | 224 |

The first version read 579 tokens at 80 tok/s and 4181 at 142. What made the difference, at 4181 tokens unless noted:

| Change | tok/s |
|---|---|
| the CPU takes the experts few tokens want | 142 to 187; 80 to 143 at 579 tokens |
| router and attention-head products made for many rows | 188 to 202 |
| groups of 4096 tokens, not 2048 | 202 to 231 |
| (groups of 8192: 249, not taken: 160 experts fewer in VRAM) | |

A request that comes while a long prompt is being read waits for the group's end: up to 18 s, with `NS_GLM_GROUP=2048` about 10 s (calculated).
With `--parallel 2` the server reads three groups in a go beside an answer, which then pauses for up to 55 s (calculated): take 2048 there too.

### Tried and not kept

- Copying experts to VRAM on the router's guess, in answers: right 80 % of the time, but the card waits for the copy: 13.5 to 14.1 against 15.0 tok/s.
- The same in prompts during attention: 4 to 5 % slower with the fewest copies, 16 to 46 % with many.
- No expert or two a layer over PCIe instead of one: 14.6 and 14.0 against 15.0 tok/s without drafts.
- Up to 5 drafts: 15.9 tok/s, against 17.0 to 17.7 with 1 to 3.
- Pages of 2 MiB, prefetch instructions, reading experts twice into the CPU's caches: no gain.

## The server

Tried with the real program on a spare port: streaming, thinking apart from the answer, tool calls (whole and streamed) and their
results, cancelling (idle after 0.2 s), later turns from the prompt cache (10288 of 10291 tokens reused: 0.5 s instead of 46.5), two
requests one after the other and side by side, a prompt longer than the context, too little RAM. After it ended all RAM and VRAM were free again.

Known gaps, both in the shared server and not in this engine: it ignores `stop` strings, and it notices that a client has left during
the reading of a prompt only when the prompt is read.

## Not tried

- The pruned REAP-50 files, whose layout the loader knows; contexts over 16384 with real texts; cards other than this one; speed after hours of use.

# The plan (written before the port)

Numbers marked **calculated** follow from the file's header or from rates measured with another engine.

## The file

`GLM-5.3-Flash-Uncensored-IQ2-imatrix-MTP-ds4.gguf`: 96,505,818,432 bytes, 1412 tensors, ds4's names. All 288 experts
of every layer are there, and they all stay: none skipped, substituted or pruned.

| Part | Types | Size |
|---|---|---|
| Routed experts, 42 layers x 288 | gate and up IQ2_XXS, down Q2_K; 6.75 MiB an expert | 79.7 GiB |
| Routed experts of the MTP block, 288 | the same | 1.9 GiB |
| Token embedding | Q8_0 | 0.63 GiB |
| Everything else (KDA, MLA, indexer, hyper-connections, shared experts, dense FFN, head, MTP) | Q8_0, KDA q and k Q4_K, BF16, F32 | 7.5 GiB |

45 layers of width 4096 (3 dense, 42 MoE with 8 of 288 experts and a shared one), then one MTP block. 34 layers are KDA
(a recurrent state of fixed size), 11 are latent attention (MLA) behind an indexer that keeps 2048 tokens. Four
hyper-connection streams.

## Where everything lives (calculated)

The main question was whether decode can run without the drive. It can:

| Place | What | Size |
|---|---|---|
| RAM, page-locked | every routed expert, the MTP block's too | 81.6 GiB (cap: 88) |
| RAM, ordinary | the embedding's rows, read from the mapped file | 0.6 GiB |
| VRAM | everything but the experts and the embedding, as stored | 7.5 GiB |
| VRAM | latents and indexer for 32K tokens, KDA states and their rollback copies | about 0.7 GiB |
| VRAM | work memory | about 1 GiB |
| VRAM | a cache of the hottest experts | the rest: 5 to 6 GiB, 760 to 900 experts (6 to 7 %) |

- The VRAM cache holds *copies* of experts in RAM, so evicting one costs nothing (nextsycl swaps them instead, because
  its two 32 GB cards hold most of them).
- Dense weights stay in the file's types. Q8_0 to Q4_K would free about 2.5 GiB (about 380 experts more); that costs
  quality, so it is not planned.
- If RAM is short at the load, the engine refuses with the numbers. It does not read experts from the drive instead.

## What is kept from nextsycl

- `model.rs`: names, shapes and checks for the three layouts (ds4, llama.cpp, the fork that the REAP-50 files use). So the
  loader can read the pruned files as well; only the ds4 file is the target, and others will be marked untested.
- The forward pass, operation by operation, with its constants (`docs/glm5next.md` there).
- The semantics of sessions: KDA states copied per row for rollback, latents cut by position, checkpoints, the stop rule
  of the drafts (probability at least 0.7, running product at least 0.6).

## What changes for CUDA

- Kernels are written anew in `kernels/llm/glm5next` with `ns_llm_glm5next_*` names. The matrix products come from the
  shared templates in `kernels/ns` (they already read every type of this file).
- Experts not in VRAM are multiplied by the CPU, from RAM. That is new: nextsycl copies them to a card. The CPU code
  starts from Ergo's (copied with a note of its origin, as engines must not link each other); it has IQ2_XXS products
  but no Q2_K, which is to be written and tested against a plain version.
- Prompts go layer by layer over many rows, so each expert crosses PCIe at most once a layer and a group.
- One card: no parts, no peer copies, no Intel fused kernels.

## Where an expert is computed

To be decided by measurement, for decode and prompts separately. The choices: the CPU from RAM; copied over PCIe and
multiplied on the card; resident in VRAM. Ergo's measurements on this machine suggest the CPU for most of decode, a part
over PCIe beside it, and PCIe alone for prompts. They were taken with other types, so they are a starting point only.

## Expected speed (calculated)

A token uses 336 experts = 2.38 GB.

| Step | Assumption | Time |
|---|---|---|
| Experts on the CPU | 30 GB/s, Ergo's measured rate with IQ1_M and IQ2_XXS; Q2_K unknown | 80 ms |
| The same, part over PCIe | 30 + 10 GB/s | 60 ms |
| The card's own work | 7 GB at about 400 GB/s, and the launches of 45 layers | 20 to 35 ms |
| VRAM hits | 15 to 25 % of uses with 7 % of the experts, a guess | 10 to 20 ms less |

So **9 to 12 tok/s without drafts, perhaps 10 to 14 with them**. nextsycl reaches about 18 on two 32 GB cards with this
file. Drafts help less here than there: every row of a verify pass brings its own experts, and those are the slow part.
Loading: 15 to 30 s at 3.2 to 6.5 GB/s.

## How it is checked

llama.cpp at the commit Ergo's reference is pinned to (6790357d4) has this architecture, its MTP block included, under
other tensor names. A renamed copy of the file shares its data blocks with the original (btrfs reflink): new names and
metadata, and the 34 KDA decay vectors as -exp(A_log). The same weights then run in both programs:

1. CPU products and CUDA kernels against plain definitions written from the formulas.
2. Every layer's output for a short prompt, then logits over longer texts: top-1 agreement and KL, beside llama.cpp's
   CPU build against its own CUDA build, which shows how much two correct programs differ.
3. A factual question, answered, with its speed.

Then the speed work (alternating runs from equal temperatures; what wins by less than the spread is dropped), and the
server: streaming, separate thinking, tools, cancel, a second request, unload, refusal when RAM is short.
