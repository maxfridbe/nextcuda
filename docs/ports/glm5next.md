# GLM-5.3-Flash (glm5-next) on one 16 GB card and 124 GB of RAM

A port of nextsycl's `llm/glm5next` (Intel, SYCL) to CUDA. This file is the plan, then the record. Numbers marked
**calculated** follow from the file's header or from rates measured with another engine; nothing in this section has
been measured with this engine yet.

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
