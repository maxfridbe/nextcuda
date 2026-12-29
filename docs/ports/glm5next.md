# GLM-5.3-Flash (glm5-next) on one 16 GB card and 124 GB of RAM

A port of nextsycl's `llm/glm5next` (Intel, SYCL) to CUDA: the whole model, all 288 experts of every layer, none skipped,
substituted or pruned, in the file's own bits. It answers at about 20 tokens a second on a laptop and reads long prompts at 360 to 380.

First the record: what was built and **measured** (RTX A5000 Laptop 16 GB on PCIe 4 at 12.5 GB/s, 7 cores with AVX-512
VNNI/VBMI, 124 GB of DDR4-3200). Then the plan it started from, whose speeds were calculated.

# The record

## How it runs

- Every routed expert lies in page-locked RAM (81.6 GiB with the draft block's). The load reads them in 25 s and is done in
  31 s. If that would leave less than 12 GiB of RAM free, it refuses and says the numbers.
- VRAM holds everything else and copies of the experts wanted most lately (a use counts half after 12 tokens): 672 of
  12384 with a context of 16384, and 247 more in the work memory that only prompts need. A prompt takes back as much of that as its length asks for.
- **An answer's token**: about 3.2 of a layer's 8 experts are found in VRAM. One of the missing crosses PCIe and is multiplied on the card;
  the CPU multiplies the other 4 meanwhile. While the card does attention, idle cores read two experts ahead that the next layer's router will probably pick.
- **Drafts**: the file's own draft block proposes one token when it gives it 0.3 or more, and the model checks it together with the one before.
- **The two tokens of such a pass go one behind the other** (`line.rs`): while the CPU multiplies one token's experts of a layer, the card does the
  other's attention. A token's attention needs the one before it only as far as that layer's attention, not its experts. Here an expert crosses
  only when the token misses 5 or more for each that does, since the other token waits for the copy too.
- **Echoes** (`NS_GLM_ECHO=1`, off by default): drafts taken from the conversation itself, where its last tokens stood before and
  what followed them there (`echo.rs`). An edit of a file the conversation holds is mostly the file again. A step drafts up to 5 of them
  in place of the draft block's one; the pass checks them the same way, so the text is the same.
- **A pass of more than two tokens goes as two units one behind the other** (`NS_GLM_LINE_UNITS`, default 2): the tokens of a unit side by side,
  sharing the reads of the experts they have in common, each product of the card still a token at a time, so that a token has the bits of a pass of its own.
- **A prompt** goes layer by layer in groups of up to 8192 tokens, so an expert crosses at most once a layer and a group. The CPU
  takes the experts that few tokens want, as many as it can do while the others cross.

## Is it right?

Against llama.cpp (commit 6790357d4) with the same weights, every position of the text. The last column is llama.cpp against itself with
24 layers on the card and batches of 128, instead of all layers and 512: what two correct programs differ by.

| Text | Positions | KL, mean | Same top token | llama.cpp against itself |
|---|---|---|---|---|
| Encyclopedia | 1045 | 0.0078 (0.0068 to 0.0090 in 10 runs) | 96.7 % | 0.0072, 97.0 % |
| Chat | 579 | 0.0243 (0.0208 to 0.0278 in 3 runs) | 93.5 % | 0.0255, 93.1 % |
| Code | 844 | 0.135 (0.114 to 0.158 in 4 runs) | 86.9 % | 0.151, 87.0 % |
| Technical text | 4181 | 0.0187 (0.0183 to 0.0191 in 4 runs) | 93.7 % | 0.0195, 93.7 % |

- The fourth text is long enough for the attention's indexer (it chooses among the tokens once there are more than 2048).
- The runs differ by how the prompt is cut, and two runs with the same cut gave 0.0090 and 0.0073 on the encyclopedia: a single run
  says nothing finer than about 0.001. This model magnifies roundings: one unit in the last place in layer 0 becomes about 1 in a logit at the end.
- The newest prompt kernel (latent attention on the tensor cores) rounds its operands to 16 bits. Beside the exact kernel it replaced, run for run
  over the same cuts: encyclopedia 0.0078 against 0.0078, technical text 0.0187 against 0.0183, code 0.135 against 0.139, chat 0.0243 against 0.0229. Not told apart.
- So **two identical greedy requests may be answered in different words**: where an expert is at that moment decides who rounds its product.
- Passes of 2 to 6 tokens and every rollback give the same bits as single tokens, from position 40 and from 2100 (with no
  expert moving, products a row at a time, the draft block off): one behind the other, all side by side, in two units, in three.
- **Drafts do not change the text**: with no expert moving (`NS_GLM_CROSS=0`), one answer a process, two edits and two chats,
  greedy and sampled (seed 7), the settings switching every 8 tokens among no drafts, the draft block, echoes one behind the other,
  in two and three units, side by side, and after the block's draft (`NS_GLM_ECHO_MODE=1`): the same tokens as without drafts
  over all 1143 to 1200 of each of the 16 answers. Through the engine's own step (`nextcuda llm generate`, the conversation
  from `set_context`) echoes off and on gave the same 783 tokens, 561 of 567 echoes kept.
- 32 kernel checks against plain definitions in double precision pass, and the engine's own products (`NS_GLM_MV`) give nemotronh's bits.

## Speed

### Answers

Five real answers (facts, two chats, code, arithmetic), greedy, context 16384, the settings taking turns of 16 tokens along the same answers.

| tok/s, two runs each | no drafts | drafts |
|---|---|---|
| now (one draft from 0.3, one token behind the other, work memory lent) | 15.14, 15.42 | **19.62, 19.92** |
| the same program with those turned off (2 drafts from 0.7, side by side) | 15.08, 15.28 | 17.74, 17.98 |

Single turns range from 14 to 24 tok/s, by how well the text can be guessed; 85 % of the drafts were right.

- What each step gave, single runs: one behind the other 18.0 (no gain by itself); the CPU's products beside the card's launches and fewer crossings 19.1; the lent memory about 1 %.
- The file's own bits are the default. Fewer bits for the dense part (`NS_GLM_DENSE`) make room for more experts, and other numbers. These were measured before the speed work and with its older settings; Q5_K then gave 19.80 and 19.85 tok/s against 18.02 and 18.12:

| Dense part | KL encyclopedia / chat / code |
|---|---|
| as in the file | 0.0070 / 0.020 / 0.127 |
| Q5_K | 0.013 / 0.035 / 0.199 |
| Q4_K | 0.026 / 0.056 / 0.344 |

  With drafts Q4_K was then no faster than Q5_K beyond the spread (20.1 and 19.7 against 19.9 and 19.2 tok/s in runs with the same room), at about twice the difference: Q5_K is the one to take.
- Sampled at the server's default (temperature 1.0, top-p 0.95) 74 % of the drafts are right: 18.5 tok/s (one run).
- **Where the time goes**: without drafts 65 ms a token: 35 the experts, 24 waiting for the card, 6 the rest. With a draft 86 ms for two tokens checked: 72 the experts, 14 waiting; and 5 for drafting.
- **The ceiling** (calculated from those rates): with the experts alone, and nothing else taking time, about 25 tok/s. RAM delivers 40 GB/s, PCIe and RAM together 38.
  30 tok/s is out of reach on this machine with every expert kept and the file's bits.

### Copies: drafts from the conversation (echoes)

`NS_GLM_ECHO=1` (off by default) drafts from the conversation itself (`echo.rs`: museglimmer's echo index, after Sneo, MIT).
It keeps every pair of neighbouring tokens and where it stood; the latest 64 places of the last pair vote for the token that
followed them, each by the length of its match squared. A step drafts the winner when its match is at least 12 tokens
(`NS_GLM_ECHO_MIN`) and it has at least half the votes (`NS_GLM_ECHO_SHARE`), then goes on from it, up to 5 (`NS_GLM_ECHO_MAX`).
They take the place of the draft block's draft in that step, and the block is not run. The pass checks them as it checks the
block's, so the text is the same. The server gives the engine the conversation through `set_context`; the CLI and the server
count them as prompt-lookup drafts.

Two edits of files the prompt holds (a Python class, a Rust module: about 1250 prompt tokens each), context 16384, the settings
taking turns of 32 tokens along the same answers, the machine cooled down between processes; sampled at temperature 1.0, top-p 0.95, seed 11:

| tok/s | greedy, two runs | sampled | steps with echoes | echoes right |
|---|---|---|---|---|
| no drafts | 13.58, 13.58 | | | |
| the draft block (installed) | 19.19, 19.21 | 18.98 | | |
| echoes from 12 tokens | 21.95, 21.98 | **22.35** | 79 %, 80 % | 96.6 %, 99.2 % |
| echoes from 8 tokens | **22.13, 22.20** | 22.10 | 83 %, 85 % | 97.7 %, 97.9 % |
| from 8, a pass's tokens one behind the other (`NS_GLM_LINE_UNITS=0`) | 19.76, 19.78 | | 80 % | 98.4 % |

The five answers of the table above, in turns of 16 tokens rotated over four processes so that each setting had every turn
once; the sums of the four, so the same tokens give or take a draft at a turn's end (the spread is about 1 %):

| tok/s | greedy | sampled | steps with echoes, greedy / sampled | echoes right, greedy / sampled |
|---|---|---|---|---|
| the draft block | 19.55 | 18.59 | | |
| echoes from 12 tokens | 19.85 | 18.45 | 1.1 % / 0.4 % | 48 of 50 / 1 of 20 |
| echoes from 8 tokens | 19.54 | 18.48 | 1.8 % / 1.3 % | 56 of 80 / 18 of 60 |
| from 8, while 3 in 4 lately were right (`NS_GLM_ECHO_TRUST=0.75`) | 19.42 | 18.41 | 0.9 % / 1.2 % | 26 of 37 / 33 of 55 |

- **Why units**: with a pass's tokens one behind the other each costs about 48 ms however many there are, since each reads
  its own experts from RAM (41 ms of the CPU's products). On these edits the draft block's one draft is already right 240
  times of 240, so five echoes gained only the block's 5 ms and the 4 ms a pass costs besides its tokens: 19.2 to 19.8 tok/s.
  Two units of neighbouring tokens share the reads of the experts they have in common: a pass of 5.3 tokens takes 233 ms instead of 255.
- **Chats** hold few long repeats: echoes in about 1 % of the steps, and none of the settings differs from the draft block
  beyond the spread. Sampled text strays from its earlier wording more often, so most echoes there were wrong.

### Prompts

| Tokens | 55 | 579 | 1045 | 4181 | 10268 |
|---|---|---|---|---|---|
| tok/s, draft block on (two runs, within 1 %) | 41 | 169 | 224 | 363 | 383 |
| before this round | 39 | 134 | | 225 | 224 |

What made the difference, at 4181 tokens unless noted:

| Change | tok/s |
|---|---|
| the CPU takes the experts few tokens want | 142 to 187; 80 to 143 at 579 tokens |
| router and attention-head products made for many rows | 188 to 202 |
| groups of 4096 tokens, not 2048 | 202 to 231 |
| the 64 attention heads' products on the tensor cores | 225 to 265 |
| groups of 8192 (the memory goes back to the experts for the answer) | 265 to 293 |
| latent attention on the tensor cores (2.9 to 0.33 s), the router's product without its memory conflicts (0.93 to 0.44 s) | 293 to 365 |

`NS_GLM_GROUP=16384` read 10268 tokens at 436 tok/s (one run), for about 20 experts fewer in VRAM. Of the 11.5 s that 4181 tokens take,
6.7 are the routed experts, most of it PCIe (12.5 GB/s): 55 GB cross.

A request that comes while a long prompt is being read waits for the group's end: up to 21 s (calculated), less with a smaller `NS_GLM_GROUP`.
With `--parallel 2` the server reads three groups in a go beside an answer, which then pauses for up to a minute (calculated): take 2048 there.

### The card's products (`NS_GLM_MV`, `NS_GLM_LINE_DENSE`, both off)

- `NS_GLM_MV=1`: the card's products of a pass's rows through the engine's own kernels (`glm_mv.cu`). A Q8_0 block is nine aligned
  words where nemotronh's kernel reads 17 halves, Q4_K's 16-byte head one load, a row a warp. The latent attention's 64 heads
  (8 or 16 pieces a row) keep every lane busy. A unit's rows go in one launch that reads each matrix once, and each row still gets the
  bits of a product of its own: each lane adds the same pieces in the same order and the sums meet as in nemotronh's kernel.
- `NS_GLM_LINE_DENSE=1`: the three dense layers before the first of experts go once for all the rows of a verify pass instead of a
  unit at a time. Nothing on the CPU overlaps them, and with MV each of their matrices is read once.
- **Alone on the card** (cudaEvent, the engine's shapes, a column, best of 5): nemotronh's products of a token 20.7 ms back to back,
  ours 19.3. The output head 1723 to 1561 µs (391 to 432 GB/s), the dense layers' 143 to 128 µs, the latent attention's output 187 to 169,
  the k_b heads 41.5 to 25.3. The large matrices already ran at 370 to 410 GB/s, so a token's card work has little more to give.
- **Answers**: one process for each setting over the whole answer, the installed settings otherwise (experts crossing), context 16384:

| tok/s (ms a token) | installed | MV | MV + LDENSE |
|---|---|---|---|
| edit, greedy (414 tokens, 73 passes) | 22.90 (43.7) | 24.96 (40.1) | **25.16 (39.7)** |
| edit, sampled, seed 7 (the same 414 and 73) | 22.83 (43.8) | 24.71 (40.5) | **24.94 (40.1)** |
| chat, greedy (311 tokens, 176 passes) | 20.02 (50.0) | 20.65 (48.4) | **21.23 (47.1)** |
| chat, sampled, seed 7 (313 tokens, 191 passes) | 18.90 (52.9) | 19.54 (51.2) | **20.06 (49.9)** |

  Waiting for the card fell from 17.2 to 5.0 ms an edit pass and from 16.0 to 12.2 ms a chat pass. Without drafts (settings taking
  turns of 16 tokens over the five chats, two runs) MV gave 15.63 and 15.62 tok/s against 15.36 and 15.29.
- **The same bits**: `test/check.cpp` checks mv and mv_ptrs against nemotronh's products bit for bit (6 shapes, 1 to 8 columns
  alone and together, both kinds of heads). `glm rows` with both on: 2 to 6 rows at once the same bits as one at a time, at
  position 40 and at 2100. With no expert moving, two edits and two chats, greedy and sampled, the installed setting against MV and
  LDENSE taking turns of 8 tokens with the draft block, no drafts, three units and nemotronh's products: the same tokens over
  all 800 to 810 of each answer. With experts crossing, the runs of the table: the same tokens in all three columns.

### Tried and not kept

- A better rule for which experts VRAM keeps (simulated on recorded answers, 786 places): ours finds 40.2 % of the uses there, the best of the others 40.3 %, with copies made after the use 41.5 %.
  One that knows the future would find 56 to 62 %.
- With the tokens one behind the other, an expert sent a layer ahead on the next router's guess: 17.0 with one and 15.8 with two, against 19.3 tok/s: 68 % of the guesses were right, but the card waited for the copies.
- Two or more drafts there: 17.1 to 18.5 tok/s. A gate of 0.1 or 0.5 instead of 0.3: no difference.
- 6 CPU threads instead of 7: the same speed, so RAM is what limits the experts.
- Copying experts to VRAM on the router's guess, in answers: right 80 % of the time, but the card waits for the copy: 13.5 to 14.1 against 15.0 tok/s.
- The same in prompts during attention: 4 to 5 % slower with the fewest copies, 16 to 46 % with many.
- No expert or two a layer over PCIe instead of one: 14.6 and 14.0 against 15.0 tok/s without drafts.
- Up to 5 drafts: 15.9 tok/s, against 17.0 to 17.7 with 1 to 3.
- Pages of 2 MiB, prefetch instructions, reading experts twice into the CPU's caches: no gain.
- Echoes with all tokens of a pass side by side (each product of the card a token at a time, the same bits): 17.6 against 20.4
  tok/s one behind the other. The experts' products drop to 36 ms a token, but the card waits 88 ms a pass for the CPU.
- Three units instead of two: 21.4 against 22.1 tok/s.
- Echoes from 4 tokens: on the edits as from 8 (19.8 against 20.0, one behind the other); on the chats 27 of 45 right against 8 of 20.
- The draft block run every step and echoes only where its draft agrees (`NS_GLM_ECHO_MODE=1`): 19.6 against 20.0 on the edits
  (its 5 ms every step), and no better on the chats.
- More than 5 drafts a pass: the indexer's ring holds 8 positions, so a pass checks at most 6 tokens.
- Each setting alone over the five chats, one process after the other: 19.07 tok/s for the draft block, then 18.2, 17.8, 16.8,
  15.5 and 15.0 for the next ones, whatever they were. The machine slowed down over the hour of runs, so the tables above come from
  processes with pauses between them.

## The server

Tried with the real program on a spare port: streaming, thinking apart from the answer, tool calls (whole and streamed) and their
results, cancelling (idle after 0.2 s), later turns from the prompt cache (10288 of 10291 tokens reused: 0.5 s), two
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

## The read after a reply (2026-12-29)

A reply ends with `<|user|>`, which also begins the next turn, so after a reply without thinking the session holds all of what the
warm prefill would read, or that and the one token more; the server took a live session only when it was shorter, and read the reply
again (1.0-1.9 s in short chats). It now keeps such a session (`holds` in serve.rs), and no draft goes past a token that ends a turn.

- 14 turns in 4 chats (effort low): 5 of 13 reads after a reply gone (<= 0.1 s instead of 1.0-1.8 s). The other 8 follow replies that
  thought: the next turn leaves the thinking out, so the answer has to be read again, from the reply's start.
- Greedy texts: each build repeats its own (3 runs each); 5 of 14 differ between the builds. The build before differs from itself in
  9 of 14 when the same chats come in another order: a text depends on what the server read before it (likely which experts are in
  VRAM and which are the CPU's; not traced).
