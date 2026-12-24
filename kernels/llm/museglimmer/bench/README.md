# Row-invariant products for 1..32 rows: an experiment (not built, not wired in)

Phase E of the Muse Glimmer port tried to make the verify pass cheaper with one product family serving plain decode
and the verify pass alike. The family had to read each weight block once for every row of a pass and give a row the
same bits however many rows share the pass, so greedy drafted text stays plain text. `mg_mv.cu` holds the two
kernels as measured. They are correct and invariant. Under the card's sustained power cap they are not faster than
the tile products the engine uses with the drafter, so they stay here.

- `mg_mv.cu`: the kernels. `kernels/build.sh` compiles `llm/<kind>/*.cu` only, so this folder is never built into the
  library.
- `mvbench.cu`: the bench. On a dumped tensor it runs these checks and timings:
  - the decode check against `nh_blocks.cuh`;
  - the error of each product against an exact product (double sums over the decoded values and the float activation);
  - bit-identity across pass sizes 1, 3, 8, 13, 16 and 31, starting at every offset;
  - the decode products (`ns_nh_mmvq_one`) at 1 and 8 columns;
  - the tile products (`ns_q35_mmq` with its quantize) and both kernels at 1..32 rows, interleaved row count by row
    count, best of 3 rounds x 7 timings.
- `build.sh`: builds the bench with nvcc against the repo's `dist/libnextcuda-llm.so`.
- `ggdump.py`: dumps a tensor from the GGUF (`python3 ggdump.py MODEL.gguf blk.4.ffn_up.weight w.bin`).

Usage: `./mvbench W.bin TYPE N_IN N_OUT`. TYPE is the GGUF type number (12 Q4_K, 13 Q5_K, 18 IQ3_XXS, 21 IQ3_S,
22 IQ2_S). On deepthought the bench runs in the driver container, with `LD_LIBRARY_PATH` naming `dist` first.

## The two kernels

Both kernels:
- read a warp's 16 rows a step (256 values) at a time, in coalesced 16-byte loads, into registers one step ahead;
- store each row realigned into shared memory an odd number of words apart, so a lane decoding its own row at the
  same offset as the others shares no bank;
- have each lane decode one (row, piece) into the warp's tile;
- split K by the matrix's shape alone and add the shares in split order.

They differ in numerics:

- **`mma_k` (int8, `ns_mg_mv`)**: the activation is int8 with a scale per 32 (Q8_1's numerics, laid out planar). Each
  piece's integer sums come from `mma.m16n8k32`, are scaled on their own and are added in K order. Its accuracy is
  the decode products'.
- **`hv_k` (half, `ns_mg_hv`)**: the weights are decoded to halves with their scales (one rounding). The activation is
  halves, each row times a power of two that keeps it in range, undone on the result. The sums stay f32 in the
  `mma.m16n8k16` accumulators. There is no per-piece float work. Its error against the exact product is 3.5e-4 to
  7.3e-4, against 5.4e-3 for both int8 paths. Its decode costs more.

## Measured (2026-12-24, RTX A5000 laptop, µs a product, sustained)

Each cell is tile / int8 mma / half mma. The tile column includes its quantize; the engine caches that per input, so
the tile products are slightly better than shown.

| Matrix | 1 row | 8 rows | 16 rows | 32 rows | decode products, 1 row |
|---|---|---|---|---|---|
| ffn_up IQ3_S 6656→19968 | 250 / 283 / 288 | 320 / 289 / 295 | 335 / 347 / 387 | 366 / 449 / 609 | 146 |
| ffn_down IQ3_S 19968→6656 | 222 / 292 / 282 | 283 / 315 / 298 | 298 / 365 / 389 | 333 / 482 / 626 | 144 |
| ffn_gate IQ2_S 6656→19968 | 279 / 255 / 249 | 362 / 261 / 261 | 388 / 347 / 359 | 440 / 452 / 547 | 114 |
| attn_q Q4_K 6656→4096 | 57 / 74 / 64 | 62 / 81 / 72 | 68 / 98 / 90 | 83 / 129 / 176 | 40 |
| attn_gate IQ3_XXS 6656→4096 | 57 / 52 / 70 | 63 / 62 / 85 | 70 / 80 / 99 | 82 / 108 / 173 | 34 |

## What was learnt

- **The card is power-capped under sustained load.** At 113 W the throttle reason is the software power cap and the
  SM clock drops from 1815 to about 1275 MHz. Instruction-heavy kernels slow down. The memory-bound decode products
  do not: they stay at 390 GB/s.
  - Single-shot timings of the same kernel ranged from 204 to 283 µs, depending on the card's state.
  - Compare kernels interleaved, best of rounds, and judge by the engine.
- **The i-quants' decode is the cost, not the bytes.**
  - An IQ3_S piece takes about 100 instructions, most of them shared-memory traffic: 8 codebook lookups (random
    banks) and the raw bytes.
  - With the decode skipped, the kernels run at about 145-160 µs on ffn_up at 1 row, close to the decode products
    (146).
  - The decode products hide the same decode because they have little else to do.
- **Choices that paid:**

| Change | Effect |
|---|---|
| Codebook in shared memory (vs the global table) | -7% |
| Odd-word row stride with realigned rows (vs a 32-word stride: 16-way conflicts) | mma 250 → 204 µs |
| `i2f` by the 2^23 magic (vs the int→float conversion, a quarter rate on sm_86) | removes the many-row epilogue's conversion bottleneck |
| Computed sign masks (vs a table) | 263 → 211 µs |

- **Choices that did not pay:**

| Change | Effect |
|---|---|
| A lane-per-row dp4a "walk" kernel (the decode products' instruction count, but 230+ µs at 1 row; cause not found without a profiler) | slower |
| Half codebook tables, or sign tables in shared memory | twice the shared-memory traffic |
| Weights two steps ahead | no change |
| Higher occupancy by launch bounds | no change |

- **Many rows are bound by the activation's traffic.**
  - With 64 rows a block, a 32-row pass reads the activation 312 times on ffn_up: 133 MB from L2, against 57 MB of
    weights.
  - 128 rows a block halved that: skipped-decode 549 → 354 µs. It cost wave quantization at 1 row (158 → 190).
- **Invariance held** for both numerics on every shape: int8 sums are exact, and the half tensor cores gave a row the
  same bits at every position in the tile.
- **The one launch bug found:** the first activation buffer was wrong when a split share started on an odd step.

## Where the verify pass's time is (by these numbers)

At 32 rows the products total about 77 ms of the 103 ms pass: about 1.4 ms a layer at tile speed times 52, plus the
head. About 26 ms is outside the products, against about 11 ms at 1 row.

Further leads:
- the attention over the tree's rows;
- per-128 integer accumulation for the int8 kernel: the tile products' numerics, which cut the epilogue about 2.5x;
- for the half kernel, a decode that costs no more than the int8 one.
