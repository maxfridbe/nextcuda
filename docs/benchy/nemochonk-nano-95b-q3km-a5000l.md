# NemoChonk-Nano-95B-A7B Uncensored Q3_K_M on one RTX A5000 Laptop (16 GB), 2026-12-19

The port's before and after against llama.cpp on the same box. Box: RTX A5000 Laptop (16 GB, 48 SMs, sm86, PCIe 4.0 x8),
Xeon W-11955M (AVX-512 VNNI; 7 of 8 cores online), 124 GB RAM; one power budget for CPU and GPU. Model:
aimlapi/NemoChonk-Nano-95B-A7B-Uncensored-GGUF @ 3586e682, `NemoChonk-Nano-95B-A7B-Preview-Uncensored-Q3_K_M.gguf` (47.6 GB;
2.6 GiB dense weights on the card, 41.7 GiB of experts in pinned host memory, ~3,600 of the 14,336 experts cached in VRAM).

Method: a server with one slot and a 32K context, the frozen replay corpus (DSv41's, sha 73cf9a0c) through `replay.py` - greedy,
streamed, thinking off; prefill = prompt tokens / time to the first token; decode = tokens / streaming time. Both servers under
the same guard, the card freed by maintenance mode, Xid 0 -> 0 on every run. llama.cpp: c6d7b7c1b (PRs #35025 + #35028, CUDA
sm86), `-ngl 99 -fa on -c 32768 -cmoe -t 7 --moe-cache-fit`, two batch shapes (its best decode and its best prefill).

## Full replays (tok/s)

| | p750 (648) | p2.8K (2486) | p10K (9937) | m750 | m2.8K | m10K | chat1 / chat2 / chat3 |
|---|---|---|---|---|---|---|---|
| llama.cpp ub1024 -b 4096 (best decode) | 2.8 s = 231 | 8.3 s = 300 | 29.3 s = 339 | 32.16 | 33.58 | 34.20 | 37.47 / 35.96 / 38.50 |
| llama.cpp ub4096 (best prefill) | 2.9 s = 223 | 4.5 s = 552 | 15.5 s = 641 | 31.59 | 32.77 | 33.10 | 36.64 / 35.47 / 37.91 |
| nextcuda, first port with a VRAM cache (cache1, quick) | 7.4 s = 88 | | | 20.20 | | | 22.79 |
| **nextcuda cdfc636** | 3.7 s = 175 | 3.7 s (*) | 11.1 s = 895 | **41.17** | **39.74** | **38.74** | **45.40 / 44.72 / 47.06** |

(*) p2.8K follows p750 in the replay; both servers keep the slot's earlier prompt, so its first 648 tokens may be reused.

Decode is 21-28 % above llama.cpp's best on every request; prefill is faster from 2.8K tokens up, slower at 750 (a pass of any
size streams most experts over the x8 link once: ~3 s; llama.cpp keeps a larger share of its cache through a prompt).

## Where it came from (decode tok/s; quick replays m750 / chat1 unless marked)

| step | m750 | chat1 |
|---|---|---|
| experts all read in place from pinned host memory | 9.6 (CLI) | |
| LRU VRAM cache, misses uploaded then run on the card | 20.20 | 22.79 |
| silo xmv (int8 expert products, the tile's entries a template parameter) | 28.92 | 34.68 |
| MoE routed before the mixer; picks and tables in mapped memory; uploads hidden behind the mixer | 33.65 | 39.62 |
| prompt rounds (4096-row passes; numerics of prompts changed, a new id baseline) | 32.46 | 39.58 |
| misses multiplied by the host (AVX-512 VNNI, the card's bits) beside the card's cached experts; fused decode products; the ampere-laptop-16g xmv | 39.81 | 46.51 |

Prefill: 2.8K 120 -> 547 tok/s (CLI) with 4096-row passes in an arena borrowed from the expert cache, the next MoE layer's experts
uploaded during the current one (one batched copy a layer), the silo's grouped tensor-core expert products, attention and the DSA
indexer through cuBLAS products, the router as an f32 GEMM.

## Correctness (against llama.cpp's CPU reference)

- 32 greedy tokens of a chat prompt: the same. KL on 530 rows 0.00631 (top-1 95.3 %, perplexity 10.917 vs 10.873); the DSA
  long text (4652 tokens, 300 rows scored past 2048 keys) 0.00496 (top-1 98.3 %, perplexity 10.176 vs 10.106).
- Decode's expert products are bit-exact between the card, the variant and the host (`nextcuda llm kernels`); every speed round
  above kept the replay's token ids except where marked.
