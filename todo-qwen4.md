# todo: qwen4 (Qwen4-35B-A3B NVFP4) on the 5070 - what is left against Basalt

Where it stands (2026-12-12, after `bae898e`; one `bench/pp.sh` run a depth, ctx 131072, the `vs/p*.ids` prompts;
Basalt's column its saved `vs/basalt-*.log`, 2026-12-11):

| prompt | Basalt prefill | ours | ours / Basalt |
|---|---|---|---|
| 1K | 2,074 tok/s | ~1,690-1,760 | ~82-85 % |
| 8K | 5,497 | ~4,800-5,070 | ~87-92 % |
| 28K | 6,158 | ~6,240-6,320 | ~102 % |
| 59K | 6,425 | ~6,410-6,570 | ~100-102 % |
| 115K | 7,063 | ~6,450 | ~91 % |
| decode | 101-129 tok/s | 66-86 | ~65 % (not worked on yet) |

KL against the reference 0.022-0.030 (noise 0.021-0.035). Not yet re-run as a whole ladder (`bench/vs.sh`).

## Prompt (prefill), largest first

- [ ] **Host-KV gather at long prompts (115K: `sj_gather` 0.86 s).** At a 131K context most of the sjk4 KV sits in
      pinned host memory; each pass gathers the selected rows over PCIe. Options: keep the newest / most-selected
      groups resident in VRAM (an LRU of KV groups), gather once per chunk rather than per layer pass where the
      selection overlaps, or overlap the gather with the previous layer's MoE on a second stream (the copy engine is
      the one also staging experts - measure the contention first).
- [ ] **`gemm_k` (i8 products) 4.6 s at 115K** - the largest single kernel. Try BN 128 / 3-stage tiles for the large
      n products, split-k for the narrow ones; compare per-shape with Basalt's (it has no int8 path: its products are
      FP4 TMA - port the TMA dense path for the attention/HC products and measure KL).
- [ ] **Per-MoE-chunk host round trip (115K: 0.29 s, 640 syncs).** The chunk's plan (expert tables) is built on the
      host from the router's output, so each chunk waits for the router. Build the tables on the GPU (a counting
      kernel + prefix sum, as Basalt does) and drop the sync; worth ~4 % at 115K, more at 8K.
- [ ] **First pass's n-gram (PLE) wait (0.27 s at 115K; 65K rows in 311 ms cold).** The 21.8 GB table does not fit
      the page cache on a 31 GB box. Prefetch the next chunk's rows while the current chunk runs (the ids are known
      up front), or keep a hot-row cache in pinned memory sized from a row-frequency profile.
- [ ] **The context-size effect.** The same kernels run 14-30 % slower at some context sizes (131K vs 64K) with the
      same prompt. Unexplained: check L2 / TLB pressure from the larger KV arena, and the lent expert arena's
      placement (`lend_set`) - compare nsys at 64K and 131K on one prompt.
- [ ] **Short prompts (1K, 8K): PCIe-bound expert staging (~12.5 GB a pass at 1K).** Every lent expert is staged
      each pass. Options: stage only the experts the pass's router actually picked (route first, then stage - needs
      the router's output before the layer's staging, i.e. one layer of lookahead routing), keep the most-used
      experts of each layer resident instead of lending all 2,384 slots, or skip lending below a prompt size where
      the VRAM experts alone are faster (find the crossover). Tried: lending only as many slots as a pass needs
      (`NS_QW4_LEND_FIT`) - no gain, dropped.
- [ ] **Re-run the full ladder** (`bench/vs.sh`) once a few of the above land, and refresh the table.

## GGUFs (the stock UD files and sergiogmn's Cyber builds)

- [ ] **Prompt reads on GGUF experts are 4-10x slower than the NVFP4 pack** (5070, 8K: UD-IQ4_XS ~990 tok/s,
      Cyber Q3_K_M ~1,100, GSQ IQ2_S ~920, GSQ IQ3_XXS ~630, Q5_K_M ~410, against the pack's ~4,800). Lending and
      the staged FP4 path are the pack's only; the GGUF experts go through the generic grouped path. Port the lending
      and the int8 tiles to the k-quant / i-quant experts (or repack them to NVFP4 at load).
- [ ] **Experts larger than host memory (Cyber Q6_K 24.6 GiB, Q8_0 ~32 GiB of experts on a 31 GB box).** Every
      expert's host copy is pinned, the VRAM ones' too. Pin only the experts without a VRAM slot and read a VRAM
      expert's bytes from the file when it is evicted and swapped back in; until then the load refuses
      (`NS_QW4_HOST_HEADROOM_MIB`) rather than starving the host - Q6_K froze brainiac-nvidia for 35 minutes.

## Decode

- [ ] **66-86 vs Basalt's 101-129 tok/s.** Not profiled in this round. Start with `bench/prof.sh` on a decode-only
      run: per-token launch count (graph capture?), the MoE's expert reads (VRAM hit rate vs host), the draft
      acceptance (`NS_QW4_DRAFTS`), and the sparse attention's gather at long contexts.

## Tried and dropped (so they are not tried again)

- Lending fitted to the pass (`NS_QW4_LEND_FIT`): no measurable gain.
- Selection with keys in registers (0.70 -> 0.85 s) and with match_any aggregation (1.0 s): slower than the radix
  select; the partitioned select (`77b1297`) replaced both.
- One int8 plane for every product: KL 0.029 -> 0.034; the HC products keep two (`NS_QW4_I8_TWO`).
- `NS_HGEMM=own` in place of cuBLAS for the half products: about even.
