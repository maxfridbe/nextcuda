# Running the LLMs

Chat on the two 12 GB cards: Qwen3.8-27B, Inkling-2-Mini and Nemotron-Labs Cascade-3 whole across both, Nemotron 3.5 Super (120B) on one with its experts streamed. The
settings are in [environment.md](environment.md); the model cards in [models.md](models.md).

## Qwen3.8-27B over both cards

**Qwen3.8-27B GSQ-RCO IQ3_S** (`llm/qwen35`; 48 gated DeltaNet + 16 gated attention layers, dense SwiGLU, its MTP
draft head, the vision tower) whole in the two cards' VRAM, nothing streamed: the 5070 does the work (40 of the 64
layers, the head and the draft block), the 3060 supports it (the other 24 layers, the vision tower). 80K context with
pictures (`NS_Q35_VISION=0`: 96K text only), the cache as q8_0. The same file brainiac-llm's llama.cpp serves.

```sh
curl -s http://127.0.0.1:8000/v1/chat/completions -H "authorization: Bearer $TOKEN" -H 'content-type: application/json' \
     -d '{"model": "qwen3.8-27b-gsq-iq3s", "messages": [{"role": "user", "content": "Hello"}],
          "chat_template_kwargs": {"enable_thinking": false}}'
```

`"think_budget": 0` (nextsycl's field, on `/v1/chat/completions` and `/internal_api/chat`) does the same: the thinking is
closed in the prompt before it starts (`<think>\n\n</think>\n\n`); another number leaves it as the effort says.
`/internal_api/chat`'s last line carries `vision_seconds`, the pictures' time through the tower (it comes before the reading,
so `read_seconds` does not have it). `image.describe` ([image.md](image.md)) is this model reading a picture.

Measured on the box against llama.cpp (b11112, its `qwen3.8-vision` / `-text` presets: q8_0 cache, flash attention,
MTP drafts) on the same prompts, greedy:

| | nextcuda | llama.cpp |
|---|---|---|
| a 16.6K-token prompt read | **1,200 tok/s** (CLI), ~1,160 through :8000 | 925 |
| a 3.1K-token prompt read | 1,010 tok/s | - |
| a 256-token story written | **44 tok/s** | 35.4 |
| written after the 16.6K prompt | 44-53 tok/s | 43.6 |

What it took (2026-10-18, from 691 tok/s and 31 tok/s that morning):

- **Both cards at once.** A prompt is pipelined like llama.cpp's ubatches: the 3060's layers of chunk k+1 are queued
  before the 5070's of chunk k, the rows cross by `ns_copy_peer_async` (pinned staging, ordered by events on the
  devices - the host never waits), chunks before the last read nothing back, token rows upload through pinned slots.
- **One CUDA graph a card a chunk.** A chunk is ~1,000 kernels a card; launched one by one they filled the stream's
  queue and the single host thread waited, leaving the 3060 idle ~80 ms a chunk. Captured and launched as one graph
  each, the 3060 is busy 13.2 of 14.3 s.
- **The work on the faster card.** The planner picks the chunk (512 rows) that leaves the 5070 the most layers; the
  cache as q8_0 (272 bytes a head's row, not 512) made room for them.
- **Prompt attention:** the queries in registers, key / value tiles in two `cp.async` stages, the hardware exponent:
  25% faster on the 3060.
- **The decode and verify products are nextcuda's own** (`nh_iq.cu`, shared with Nemotron, since 2026-11-13): a group
  of warps takes R rows (more as the rows a pass grow), K split over the group's warps where the rows are long and few;
  R and the split chosen per card from timing every shape on this model's matrices. Against ggml-cuda's MMVQ (before):
  decode 60.9 tok/s, not 53.9 (the 3119-token story, 5070 + 3060, the same tokens and drafts accepted, KL 0 to its
  logits), verify passes of 1..8 rows 8-20 % shorter (31.9-54.3 ms, not 34.8-67.9).
- **The prompt products are nextcuda's own** (`q35_tiles.cu`, since 2026-11-14; ggml-cuda's MMQ, vendored from
  llama.cpp, before - removed from the tree): x quantized
  a scale a 128 values, the sums integer within it; short prompts and the grid i-quants through MMQ's own structure
  (load_tiles / process_tile, stream-k, ported), the rest through a producer / multiplier pipeline. The model's matrices'
  summed time against MMQ's: 16 rows 0.98 / 0.95 (5070 / 3060), 47 0.97 / 0.92, 128 0.98 / 0.99, 512 0.95 / 0.99.
  Through the engine: 181-token prompt 461 tok/s (MMQ 382), 703 tokens 740 (662), 3119 1168 (1028), 16.6K 1343 (1266);
  KL to MMQ's logits 0.0015, perplexity over 3000 tokens 7.582 (7.575).

Settings ([`environment.md`](environment.md)): `NS_Q35_PIPE`, `NS_Q35_GRAPHS`, `NS_Q35_KV`, `NS_Q35_KV_ROT`, `NS_Q35_DRAFTS` (2),
`NS_Q35_CHUNK`, `NS_Q35_HEAD`, `NS_Q35_VISION`; `NS_PROFILE=gpu NS_Q35_PROFILE=1` times every kernel by card and phase.
`nextcuda llm generate MODEL.gguf --gpu 1,0 --ctx 81920 --prompt-file F --effort none` is the engine without the server.
**The context's format** (`NS_Q35_KV`, `NS_Q35_KV_ROT`): per card, chosen by the plan. Measured after the 16.6K prompt,
256 tokens teacher-forced (`llm generate --score TEXT --ref OUT`) against the half cache, where only changing the chunk
size gives KL 0.00093:

| `NS_Q35_KV` | 3060 / 5070 | KL mean (max) | top-1 same | 80K: 5070 layers, prompt | 192K |
|---|---|---|---|---|---|
| `auto` (default) | half / q8_0 | 0.00054 (0.003) | 97.3% | 40, 1,230 tok/s | q8 / q8: 873 tok/s |
| `q8` | q8_0 / q8_0 | 0.00080 (0.005) | 97.7% | | |
| `q4` | q4_0 / q4_0 | 0.0082 (0.24) | 93.4% | | |
| `q4` + `NS_Q35_KV_ROT=1` | q4_0 rotated | 0.0055 (0.21) | 97.3% | | |
| `auto-q4` + `NS_Q35_KV_ROT=1` | half / q4_0 rotated | 0.0032 (0.017) | 96.5% | 45, 1,493 tok/s | 1,145 tok/s |

q8_0 is within the noise; q4_0 is ~3-9x it, the rotation (a 32-block Hadamard transform of keys, values and queries,
QuaRot's) taking a third off. q4_0 on the 5070 is the fast and long-context choice: five more layers there.

**For code: the DSpine draft** (`qwen3.8-27b-gsq-iq3s-dspine`, [ports/dspine.md](ports/dspine.md)): Tencent's parallel block
drafter in MTP's place, 7 drafts from one pass of its five layers, verified the same way. Greedy 256 tokens: code 75 tok/s
against the MTP card's 57 (4.9 tokens a round against 2.6); prose 32-38 against 44 and a 15K-token document 49 against 52 -
so MTP stays the default. Its 1.9 GiB go on the 5070 (layers move to the 3060: prompts ~15% slower), at 48K of context so a
speech model still fits on the 3060. Verify passes of 6-8 rows take MMQ's products (`NS_Q35_VERIFY_MMQ`) and `q35_vq8`'s
(`NS_Q35_VQ8`: each i-quant block decoded once for all the rows, on the int8 tensor cores).

Also done: prompts with pictures are pipelined too (their positions and rows through pinned slots); a layer's
tensors are one allocation (one each had lost ~260 MB on the 5070 to 2 MiB rounding); a shared input is quantized
once for the products that read it; four drafts a step load at 80K.

## Looped Qwen3.8-27B over both cards

**Looped Qwen3.8-27B** (`llm/qwen35loop`, arch `qwen35_loop`; card `looped-qwen3.8-27b-gsq-iq3s`): the same GGUF as
above with its layers 24-39 run three times a token through sliderforthewin's gated workspace adapter (v3.1: an entry
gate into each extra pass, a mixer before each looped layer, per-pass LoRAs, LoopCD-Hidden) - trained to think in fewer
tokens. The qwen35 core with a looped depth (each pass its own caches; the loop and everything after it on the 5070),
the adapter on its own kernels and its silo; LoopCD on the `<think>` rows; pictures through the vision tower. 32K context; prompts ~950 tok/s, writing ~40 tok/s with MTP drafts (0.64x
the plain model's: 96 layer applications a token, not 64). `NS_QL_PASSES` (1: Qwen3.8 bit for bit), `NS_QL_LOOPCD`, `NS_QL_LOOPCD_SPAN`, `NS_QL_MTP` (the release's calibrated MTP head);
checked against a float32 reference of the release's code. The port, its checks and numbers:
[ports/looped-qwen.md](ports/looped-qwen.md).

## Inkling-2-Mini over both cards

**Inkling-2-Mini UD-Q4_K_XL** (`llm/inkling2`; a looped MoE: 24 layers, the middle twelve run three times, 128 NVFP4
experts, relative-bias attention with sinks, short convolutions, attention over the depth; the DSpark drafter) whole in
the two cards, nothing streamed: the 5070 takes the loop and as many neighbours as it holds (38-39 of the 48 layer
applications a token), the 3060 the rest, the head and the drafter; a token crosses twice. It thinks in a message of its
own before the answer (`reasoning_content`), `reasoning_effort` low / medium / high / max; tools as OpenAI's. The port,
its checks against llama.cpp and its numbers: [ports/inkling2.md](ports/inkling2.md).

```sh
curl -s http://127.0.0.1:8000/v1/chat/completions -H "authorization: Bearer $TOKEN" -H 'content-type: application/json' \
     -d '{"model": "inkling-2-mini-q4kxl", "reasoning_effort": "low", "messages": [{"role": "user", "content": "Hello"}]}'
```

## Qwen4-35B-A3B on the 5070 and host memory

**Qwen4-35B-A3B NVFP4** (`llm/qwen4`, arch `qwen4exp`; card `qwen4-35b-a3b-nvfp4`): Qwen's first Qwen4 - gated DeltaNet
and QSA sparse attention (an indexer picks 2,048 tokens a query past that length), four hyper-connection streams, a
20B-parameter n-gram embedding, 256 NVFP4 experts + a shared one - from kaushikvira's Basalt pack (`.basalt`, which
`nextcuda-gguf` opens as a GGUF). On the RTX 5070 alone: dense weights and ~4,700 experts in VRAM, every expert in 17 GiB
of page-locked host memory read over PCIe when routed there (the VRAM slots follow decode), the n-gram table read from
the file. ~53 tok/s decode, ~480 tok/s prompts at 3K; checked against transformers' model. unsloth's UD-IQ4_XS GGUF
runs on the same engine (card `qwen4-35b-a3b-iq4xs`) on the RTX 3060: its x1 slot is too slow to read host memory, so
the experts without a VRAM slot are computed on the CPU - ~36 tok/s decode, ~195 tok/s prompts. The port, its checks and
numbers: [ports/qwen4.md](ports/qwen4.md).

**Qwen4-35B-A3B-Cyber** (cards `qwen4-35b-a3b-cyber-*`, one a quant): sergiogmn's GGUFs of Qwen4-35B-A3B with a rank-2
edit of 84 tensors that removes most refusals on security work (authorized red-teaming, exploit reproduction, CTI).
The same engine; Q5_K_M and Q6_K bring a Q5_0 n-gram table (read here since 2026-12-12). Every expert's host copy is
page-locked, so the quant must fit the host: on a 31 GB box Q3_K_M through Q5_K_M and the two GSQ-RCO builds load,
Q6_K (24.6 GiB of experts) and Q8_0 (~32 GiB) are refused (`NS_QW4_HOST_HEADROOM_MIB`) - unrefused, Q6_K starved
brainiac-nvidia for 35 minutes.

**Context.** Every Qwen4 file is trained to 1,048,576 tokens. Past 64K the sealed cache's records sit in page-locked
host memory (~5.9 KiB a token, capped at half the host's available memory) and the card keeps ~1.1 KiB a token, so a
long context costs few expert slots, and decode is nearly flat with depth (sparse attention). Measured 2026-12-12 on
brainiac-nvidia (31 GB host, sjk4, one session; decode on a short prompt at that context, and filled where noted):

| model | GPU | most context | decode there |
|---|---|---|---|
| NVFP4 pack | 5070 | 1,032,601 | 54 tok/s; 51 filled to 1,020,000 (read at 3,706 tok/s) |
| UD-IQ4_XS | 5070 | 1,040,956 | 86 tok/s |
| UD-IQ4_XS | 3060 | 1,048,576 | 39 tok/s |
| Cyber GSQ IQ2_S / IQ3_XXS | 5070 | 1,046,456 | 107 / 86 tok/s |
| Cyber Q3_K_M / IQ4_XS | 5070 | 1,046,456 / 1,040,956 | 93 / 88 tok/s |
| Cyber Q4_K_M | 5070 | 963,531 (host memory) | 71 tok/s |
| Cyber Q5_K_M | 5070 | 655,829 (host memory) | 40 tok/s; 37 filled to 640,000 |

```sh
curl -s http://127.0.0.1:8000/v1/chat/completions -H "authorization: Bearer $TOKEN" -H 'content-type: application/json' \
     -d '{"model": "qwen4-35b-a3b-nvfp4", "reasoning_effort": "low", "messages": [{"role": "user", "content": "Hello"}]}'
```

## Janus-Pro-7B (text)

**Janus-Pro-7B's language model Q4_K_M** (`llm/llama`, arch `llama`: llama.cpp's plain LLaMA layout - RMS norm,
rotary attention over a half cache, SwiGLU) on the 5070, 8K context, one session: ~95 tok/s decode, ~2,000 tok/s
prompts. Janus's conversation format (`nextcuda_tok::janus_chat`); text only - its pictures are the image card
`janus-pro-7b-image`. The port and its numbers: [ports/janus-pro.md](ports/janus-pro.md).

```sh
curl -s http://127.0.0.1:8000/v1/chat/completions -H "authorization: Bearer $TOKEN" -H 'content-type: application/json' \
     -d '{"model": "janus-pro-7b-q4km", "messages": [{"role": "user", "content": "Hello"}]}'
```

## Amazon Ergo 1.1T

**Amazon Ergo IQ2_XXS** (`llm/ergo`; card `ergo-iq2xxs`, 285 GB) runs whole, no expert pruned, on one 16 GB card: the dense
part and the hottest experts in VRAM, a cache of experts in RAM, the rest read from the drive while it answers. It wants about
128 GB of RAM (the store page-locks at most 70.6 % of the machine's and stops early when the machine runs short: more than
that stalled this one) and a fast NVMe drive, which a long answer keeps hot.

```sh
nextcuda models pull ergo-iq2xxs --from DIR           # link files you have; without --from it downloads 290 GB
nextcuda llm generate ~/models/ergo/Ergo-IQ2_XXS-onecard-00001-of-00007.gguf --ctx 4096 --opt-dense q4k --prompt "..."
```

How it works, what was checked against llama.cpp and what it costs: [ports/ergo.md](ports/ergo.md); its settings: `NS_ERGO_*` in
[environment.md](environment.md).

## Nemotron-Labs Cascade-3 over both cards

**Nemotron-Labs Cascade-3 30B-A3B Q4_K_S** (`llm/nemotronh`; card `nemotron-labs-cascade-3-q4ks`): NVIDIA's agentic-coding
post-train of Nemotron 3 Nano (Mamba-2, 128-expert MoE with 6 a token, attention) whole in the two cards: the 3060 layers
0-27, the 5070 the rest and the head, a token crossing once; a long prompt pipelined over them. 64K context (the silo's
attention: the shared kernel stops at 12,288 keys); ~154 tok/s written (139 after 22K), ~700-1,300 tok/s read (llama.cpp
on the same file and cards: 150 / 141 and 2,400-3,400) - decode routed on the GPUs and replayed as CUDA graphs. It thinks
before it answers; tools in the Qwen3-coder XML form. The NVFP4 cards run Xylolabs' calibrated FP4 experts: over both
cards (`nemotron-labs-cascade-3-nvfp4`, ~133 tok/s; llama.cpp 125), or on the 5070 alone with its experts in host memory
(`nemotron-labs-cascade-3-nvfp4-5070`, ~36 tok/s), leaving the 3060 free. The port, its checks against llama.cpp and its numbers:
[ports/nemotron-labs-cascade-3.md](ports/nemotron-labs-cascade-3.md).

```sh
curl -s http://127.0.0.1:8000/v1/chat/completions -H "authorization: Bearer $TOKEN" -H 'content-type: application/json' \
     -d '{"model": "nemotron-labs-cascade-3-q4ks", "messages": [{"role": "user", "content": "Hello"}]}'
```

## Nemotron 3.5 Super

**Nemotron 3.5 Super 120B-A12B UD-IQ1_M** (`llm/nemotronh`; Mamba-2 + latent MoE + attention) on one
12 GB card. The dense weights (5.8 GiB) and the experts wanted most stay in VRAM, a cache of experts in pinned host
memory, the rest is read from the file as decode asks for it; the 3060 on its x1 link is not used.

```sh
nextcuda models pull nemotron-3.5-super-iq1m          # 46 GB, or --from DIR to link files you have
nextcuda llm start nemotron-3.5-super-iq1m            # a process (pid, log in the socket directory), up in ~25 s
nextcuda llm chat "What is the capital of France?"    # one request through the control socket, streamed
nextcuda llm status                                   # the model, the card, the prompt cache
nextcuda llm logs | nextcuda llm stop
```

The server speaks OpenAI's chat API on `127.0.0.1:8085` (`/v1/chat/completions`, `/v1/models`; `/internal_api/chat` for a page);
through the front door, `llm.chat` (or `/v1/chat/completions` on :8000) starts it when a request names the model:

```sh
curl -s http://127.0.0.1:8085/v1/chat/completions -H 'content-type: application/json' \
     -d '{"model": "nemotron-3.5-super-iq1m", "max_tokens": 200, "messages": [{"role": "user", "content": "Hello"}]}'
```

- **Prompt cache:** the server checkpoints each prompt (every attention layer's keys and values, every Mamba layer's
  state: ~175 MB + 8 KB a token) at the start of its first and last user turn and at its end, in host memory
  (`NS_PROMPT_CACHE_MIB`, the card's 2048) and then on disk (`NS_CACHE_DIR`, default `~/.cache/nextcuda/prompts`).
  A request that shares a system prompt or continues a chat reads only what is new: measured, a 1,314-token prompt
  read in 18.1 s the first time took 2.1 s the second.
- **The products** (`kernels/llm/nemotronh/nh_iq.cu`, nextcuda's own since 2026-11-13; Strata's kernels before): every
  type is read through one form (`nh_blocks.cuh`: a 32-value piece as int8 and its halves' scales and offsets), the
  decode products 1-8 columns, a layer's experts in one launch. Against Strata's on the file's tensors: expansions to
  half / float bit for bit, products within 3e-5 of the largest value; from DRAM on the 5070 Q6_K 13-41 % faster, Q8_0,
  Q4_K, Q5_K and the experts' types the same, 4-8 columns 1.5-3x faster.
- **The expert profile** (`expert-profile.txt` beside the model): which experts decode asked for. The next start fills
  VRAM and the pinned cache by it, so the first runs of a new topic are slower than later ones.
- **Memory:** `NS_NH_PINNED_GIB` is the biggest knob (the card sets 22; 25 is faster but leaves the 31 GB box little
  else, 18 slower). The prompt cache comes out of the same RAM.
- **Speed on the 5070** (`nh --bench`, [`benchy/nemotron-3.5-super-iq1m.md`](benchy/nemotron-3.5-super-iq1m.md)): decode 8-10.5 tok/s with 25 GiB
  pinned, 6-8 with the card's 22, 4-6 with 18; prompts 170-190 tok/s (a prompt longer than 128 rows borrows 2.6 GiB of
  the VRAM's hot experts for passes of 2,048 rows, read back after it).
- **Engine options** (`nextcuda llm engines`): `--opt-pinned-gib`, `--opt-chunk` (prompt rows a pass, 2048),
  `--opt-reserve-mib` (VRAM left free, 700). `NS_NH_CPU_FRAC` gives part of each layer's pinned experts to the CPU
  (the engine's own products in Rust, `llm/nemotronh/src/cpu/`: AVX2 / AVX-512, the faster per type timed at start) -
  measured slower here than the copies over gen4 x16, so it is off.
- **Open WebUI** (`http://<host>:3000`, the page's Chat link): `tooling/open-webui.sh` (re)makes its container (the
  `open-webui` volume kept) with the front door's `/v1` and token as its OpenAI connection, and
  `tooling/open-webui.service` starts it with the box. The chat model loads on the first message and unloads after
  `NS_IDLE_MINUTES`; set the connection's header `{"X-Keep-Up-S": "300"}` to keep it up between messages. Its
  read-aloud speaks through `/v1/audio/speech` (Admin > Settings > Audio: OpenAI, `http://host.containers.internal:8000/v1`,
  model `voxcpm2-int8`, a saved voice's name) - sentence by sentence, faster than it plays, beside the chat model.
  A follow-up on a long pasted document reuses its checkpoint (the prompt cache keeps the start of each reply).
- **`nh`** (`llm/nemotronh/src/bin/nh.rs`): the engine without the server - `nh MODEL --prompt TEXT --n N`, or
  `--bench 20,2000,8000 --new 128` for the numbers.
