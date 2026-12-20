# MiniMax H3 and P-H3-Image on one 16 GB card: the silo, block streaming, the speed matrix

Measured 2026-12-14 on an RTX A5000 Laptop (48 SMs, 16 GB, compute capability 8.6, Gen4 x8, held to about 114 W: the
clock sits at 1.1 - 1.4 GHz under these loads). The port itself is nextsycl's (`docs/image.md` has P-H3-Image's checks);
this page is what changed to make every H3 denoiser run on this card, and how fast each now is.

## Seconds of generation for 1 second of video

The whole job (prompt to .mp4, engine loaded) over the clip's length: 243 frames = 10.125 s, 294 = 12.25 s, 362 = 15.083 s. With the silo, seed 7.
No mark = every step run. (s) = scaled: 4 steps run through to the .mp4, the mean of the last 3 for the others. (c) = calculated: from the 15-step run of the same clip
(the rest of the job + steps x its mean step), or, where that clip was not run, from this model's four measured sizes (step = a tokens^2 + b tokens).
(f) = calculated from the fit run of that very clip: one step, the card's warm-up in it, x the steps, and its own decoders.

### minimax-h3 (INT8)

| Size | 10 s, 15 steps | 10 s, 8 steps | 12 s, 15 steps | 12 s, 8 steps | 15 s, 15 steps | 15 s, 8 steps |
|---|---|---|---|---|---|---|
| 832x480 | 62.9 | (c) 36.5 | (f) 70.5 | (f) 40.6 | (f) 78.3 | (f) 44.7 |
| 1344x768 | 307.0 | (c) 170.3 | (f) 360.4 | (f) 198.8 | (f) 429.4 | (f) 235.6 |

### minimax-h3-q4km

| Size | 10 s, 15 steps | 10 s, 8 steps | 12 s, 15 steps | 12 s, 8 steps | 15 s, 15 steps | 15 s, 8 steps |
|---|---|---|---|---|---|---|
| 832x480 | 74.9 | (c) 42.9 | (f) 80.9 | (f) 46.1 | (f) 90.7 | (f) 51.3 |
| 1344x768 | 335.7 | (c) 185.6 | (f) 387.9 | (f) 213.4 | (f) 460.1 | (f) 251.9 |

### minimax-h3-q6k

| Size | 10 s, 15 steps | 10 s, 8 steps | 12 s, 15 steps | 12 s, 8 steps | 15 s, 15 steps | 15 s, 8 steps |
|---|---|---|---|---|---|---|
| 832x480 | 75.1 | (c) 43.0 | (f) 82.1 | (f) 46.8 | (f) 91.0 | (f) 51.4 |
| 1344x768 | 336.3 | (c) 185.9 | (f) 392.4 | (f) 215.8 | (c) 440.6 | (c) 241.5 |

### minimax-h3-ref2va (INT8, 1 picture)

| Size | 10 s, 15 steps | 10 s, 8 steps | 12 s, 15 steps | 12 s, 8 steps | 15 s, 15 steps | 15 s, 8 steps |
|---|---|---|---|---|---|---|
| 832x480 | 65.8 | (c) 38.3 | (f) 73.1 | (f) 42.1 | (f) 81.7 | (f) 46.7 |
| 1344x768 | 307.4 | (c) 170.7 | (c) 347.9 | (c) 192.2 | (c) 409.1 | (c) 224.8 |

## Where a step went

A block is four matrices (qkv 5,376 -> 21,504, out 7,168 -> 5,376, fc1 5,376 -> 28,672, fc2 14,336 -> 5,376: 385M
values) and an attention of 56 heads of 128, fifty times a step. `nextcuda video job bench-silo --model ID --tokens N
--blocks N --runs N --here` times each kernel of real blocks on made-up tokens, shared and silo alternating in one
process, and compares their results. Before any silo, 2,048 tokens, ms a block: attention 13.0, the Q4_K matrices' expansion
to bfloat16 6.1, the products 27.4, the rest 2.5. The attention grows with the square of the tokens: at 8,192 it is 282 ms of
the INT8 block's 377.

What was expected, and what came of it:

| Kernel | Expected | Measured | Kept |
|---|---|---|---|
| attention, fused (no score matrix in memory) | 4x and more | 12.9 -> 2.4 ms at 2,048 tokens (5.5x), 282 -> 38 at 8,192 (7.3x) | yes |
| Q4_K expansion, a warp a 256-value block | 2x (then bound by memory) | 6.10 -> 2.39 ms (2.55x), every bit equal | yes |
| Q6_K expansion, the same way | 2x | 5.07 -> 2.61 ms at 2,048 tokens (1.94x), every bit equal | yes |
| INT8 products: rotation and quantization in one pass, the sums scaled a row at a time | 1.2x | all four matrices 74.8 -> 68.3 ms at 8,192 tokens (1.10x); the product itself, cuBLASLt's, is the rest | yes |
| bfloat16 products of our own, the gate added in the same pass | 1.1x | 27.4 -> 35.1 ms, every bit equal: **slower** than cuBLAS | no |

The silo is one, `kernels/video/h3/silo` (`dist/silo/libnextcuda-h3.so`): rule 5 gives a silo to an architecture, and the
video engine and P-H3-Image run the same denoiser through the same `crates/h3`. Each binds it before it opens its cards.
The text encoder and the video decoder use its attention and its expansion where the shapes fit. `NS_SILO=0` is the
shared kernels: with it a clip's latents are byte for byte those of the program before this change.

## Is it the same answer?

The expansions are, bit for bit. The attention and the INT8 preparation are not: they round in other places. Which is nearer
the truth was measured on real activations: q, k and v of blocks 0, 10, 25, 40 and 49 at steps 0, 4 and 7 of a clip (2,057
tokens, Q4_K_M), both kernels against float64 arithmetic on the same numbers. Relative RMS error (and the largest error, over the
result's RMS):

| | shared kernel | silo | the exact answer rounded to bfloat16 |
|---|---|---|---|
| 15 places, range | 1.8e-3 - 2.4e-3 | **1.5e-3 - 1.8e-3** | 1.4e-3 - 1.7e-3 |
| largest single error | 0.046 - 0.12 | **0.029 - 0.069** | |

The silo is the nearer one in all 15, within 10% of what bfloat16 can hold at all. (The shared kernel
rounds each probability to bfloat16 before it multiplies by v.) The two are 1.9e-3 - 2.8e-3 apart. A clip's
latents after all steps still differ (cosine 0.996 for an 8-step clip): the sampler carries a small difference a long way,
as nextsycl found between two runs of one kernel.

The INT8 preparation transforms in float32 where the shared path multiplies by a half Hadamard matrix and rounds to half; the
four products differ by 2.1e-3 - 3.3e-3 RMS between the two. That one was not compared against a float64 reference.

## Memory: chunks and streaming

- **A clip's buffers in chunks.** Only the attention needs every token at once. Over 4,096 tokens the linears take up to
  8,192 rows at a time and the MLP's wide buffers are the q/k/v buffer's memory again: 68 KB a token instead of 176.
  Before, about 19,000 tokens was the most this card took beside Q4_K_M; 1344x768 at 10 s is 73,494.
- **Blocks streamed** (`crates/h3/src/stream.rs`). On one card the engine keeps as many of the 50 blocks on it as leave the
  run its buffers, and holds the others' matrices in pinned host memory. Two buffers on the card take them in turn; a copy
  starts as soon as the block that used the buffer is done, on the copy stream, ordered against the kernels on the card
  (`nsd_feed`), so the host never waits. The blocks that stream are spread over the stack. It is automatic: nothing
  streams when the denoiser fits (on two cards the blocks are split over them, as before).
- **What it costs:** with the card capped so that 19 of 50 Q4_K_M blocks stream (3.84 GiB a step), a step of a 2,057-token
  clip took 1.99 s against 1.98, the latents identical. The estimate had been 0.7 s a step if nothing overlapped.
- **Host memory:** the streamed blocks (up to 13 GiB for INT8) beside the text encoder's 14.4 GiB pinned copy.

- **Room for the encoders.** Before a picture, clip or sound is encoded, blocks move to host memory until 5 GiB are free (the vision
  tower did not fit beside the blocks of Ref2VA otherwise).

P-H3-Image holds its text encoder (3.6 GiB) and decoder (2.25) on the card and streams 23 of its 50 blocks beside them: it
did not load on one 16 GB card before.

## Does it fit on 16 GB?

Each clip run through to the .mp4, both decoders included. "1 step" cells were run for this table: their step includes the card's warm-up. "15 steps" cells are the matrix's (lowest RAM not recorded there).
A clip that leaves under 8 GiB of RAM counts as not fitting. A cell: fits or not, steps run: frames, card peak, blocks streamed, lowest RAM available, seconds a step.

| Clip | INT8 | Q4_K_M | Q6_K | Ref2VA, 1 picture |
|---|---|---|---|---|
| 832x480, 5 s | fits, 15 steps: 124 f, 14.3 GiB, 18 streamed, RAM -, 14.2 s | fits, 15 steps: 124 f, 12.2 GiB, 0 streamed, RAM -, 18.5 s | fits, 15 steps: 124 f, 14.0 GiB, 12 streamed, RAM -, 18.5 s | fits, 15 steps: 124 f, 12.5 GiB, 27 streamed, RAM -, 15.5 s |
| 832x480, 10 s | fits, 15 steps: 243 f, 14.1 GiB, 21 streamed, RAM -, 38.1 s | fits, 15 steps: 243 f, 13.1 GiB, 0 streamed, RAM -, 46.3 s | fits, 15 steps: 243 f, 14.2 GiB, 14 streamed, RAM -, 46.3 s | fits, 15 steps: 243 f, 12.5 GiB, 27 streamed, RAM -, 39.8 s |
| 832x480, 12 s | fits, 1 step: 294 f, 14.1 GiB, 22 streamed, RAM 94, 52.3 s | fits, 1 step: 294 f, 13.5 GiB, 0 streamed, RAM 103, 60.9 s | fits, 1 step: 294 f, 13.9 GiB, 16 streamed, RAM 99, 61.8 s | fits, 1 step: 294 f, 12.6 GiB, 27 streamed, RAM 94, 54.1 s |
| 832x480, 15 s | fits, 1 step: 362 f, 14.1 GiB, 23 streamed, RAM 94, 72.4 s | fits, 1 step: 362 f, 13.9 GiB, 0 streamed, RAM 104, 84.9 s | fits, 1 step: 362 f, 14.1 GiB, 17 streamed, RAM 99, 85.2 s | fits, 1 step: 362 f, 13.1 GiB, 27 streamed, RAM 94, 75.6 s |
| 1344x768, 5 s | fits, 15 steps: 124 f, 14.3 GiB, 22 streamed, RAM -, 59.0 s | fits, 15 steps: 124 f, 13.7 GiB, 0 streamed, RAM -, 69.4 s | fits, 15 steps: 124 f, 14.1 GiB, 16 streamed, RAM -, 69.5 s | fits, 15 steps: 124 f, 12.9 GiB, 27 streamed, RAM -, 61.5 s |
| 1344x768, 10 s | fits, 15 steps: 243 f, 14.4 GiB, 28 streamed, RAM -, 197.7 s | fits, 15 steps: 243 f, 14.1 GiB, 11 streamed, RAM -, 217.1 s | fits, 15 steps: 243 f, 14.0 GiB, 24 streamed, RAM -, 217.5 s | fits, 15 steps: 243 f, 14.5 GiB, 29 streamed, RAM -, 197.6 s |
| 1344x768, 12 s | fits, 1 step: 294 f, 14.3 GiB, 31 streamed, RAM 88, 282.8 s | fits, 1 step: 294 f, 13.9 GiB, 16 streamed, RAM 96, 305.3 s | fits, 1 step: 294 f, 14.0 GiB, 27 streamed, RAM 92, 308.9 s | not run |
| 1344x768, 15 s | fits, 1 step: 362 f, 14.0 GiB, 35 streamed, RAM 86, 417.7 s | fits, 1 step: 362 f, 14.0 GiB, 22 streamed, RAM 94, 448.6 s | not run | not run |

## Before and after, 15 steps

| Model | Clip | tokens | before (shared kernels) | after (silo) | faster | blocks streamed (GiB a step) |
|---|---|---|---|---|---|---|
| minimax-h3 (INT8) | 832x480, 5 s | 14952 | 972.9 s (921.4, 43.5), 14.9 GiB | 249.0 s (213.2, 27.8), 14.3 GiB | 3.91x | 18 of 50 (6.46) |
| minimax-h3 (INT8) | 832x480, 10 s | 28998 | (c) 3826.7 s (3729.6, 87.9) | 637.0 s (572.2, 55.6), 14.1 GiB | 6.01x | 21 of 50 (7.54) |
| minimax-h3 (INT8) | 1344x768, 5 s | 37818 | (c) 6712.9 s (6600.1, 103.6) | 959.9 s (885.1, 65.5), 14.3 GiB | 6.99x | 22 of 50 (7.90) |
| minimax-h3 (INT8) | 1344x768, 10 s | 73494 | (c) 38989.1 s (38770.7, 207.1) | 3108.0 s (2965.8, 131.0), 14.4 GiB | 12.54x | 28 of 50 (10.05) |
| minimax-h3-q4km | 832x480, 5 s | 14952 | 1029.7 s (977.8, 43.8), 12.6 GiB | 312.9 s (277.1, 27.7), 12.2 GiB | 3.29x | none |
| minimax-h3-q4km | 832x480, 10 s | 28998 | (p) 3972.9 s (3876.5, 87.5), 13.4 GiB | 758.2 s (693.8, 55.6), 13.1 GiB | 5.24x | none |
| minimax-h3-q4km | 1344x768, 5 s | 37818 | (p) 6878.2 s (6767.5, 101.8), 14.0 GiB | 1115.4 s (1041.4, 65.2), 13.7 GiB | 6.17x | none |
| minimax-h3-q4km | 1344x768, 10 s | 73494 | (c) 39280.0 s (39061.9, 207.1) | 3398.9 s (3257.0, 131.0), 14.1 GiB | 11.56x | 11 of 50 (2.22) |
| minimax-h3-q6k | 832x480, 5 s | 14952 | (c) 1017.3 s (965.4, 43.8) | 313.2 s (277.4, 27.7), 14.0 GiB | 3.25x | 12 of 50 (3.53) |
| minimax-h3-q6k | 832x480, 10 s | 28998 | (c) 3950.0 s (3852.6, 88.2) | 760.1 s (695.2, 55.8), 14.2 GiB | 5.20x | 14 of 50 (4.12) |
| minimax-h3-q6k | 1344x768, 5 s | 37818 | (c) 6869.5 s (6756.9, 103.6) | 1116.5 s (1041.9, 65.5), 14.1 GiB | 6.15x | 16 of 50 (4.71) |
| minimax-h3-q6k | 1344x768, 10 s | 73494 | (c) 39285.9 s (39067.4, 207.1) | 3404.8 s (3262.5, 131.0), 14.0 GiB | 11.54x | 24 of 50 (7.07) |
| minimax-h3-ref2va (INT8, 1 picture) | 832x480, 5 s | 15777 | (c) 1055.3 s (998.1, 44.0) | 273.2 s (232.1, 27.8), 12.5 GiB | 3.86x | 27 of 50 (9.69) |
| minimax-h3-ref2va (INT8, 1 picture) | 832x480, 10 s | 29823 | (c) 4038.0 s (3936.3, 87.8) | 666.1 s (596.7, 55.5), 12.5 GiB | 6.06x | 27 of 50 (9.69) |
| minimax-h3-ref2va (INT8, 1 picture) | 1344x768, 5 s | 38759 | (c) 7043.1 s (6925.1, 103.3) | 1002.2 s (922.2, 65.3), 12.9 GiB | 7.03x | 27 of 50 (9.69) |
| minimax-h3-ref2va (INT8, 1 picture) | 1344x768, 10 s | 74435 | (c) 39916.1 s (39692.3, 207.8) | 3112.1 s (2964.6, 131.4), 14.5 GiB | 12.83x | 29 of 50 (10.41) |

## The calculation against the measured cells (seconds a step)

| Cell | measured | calculated | error |
|---|---|---|---|
| minimax-h3 (INT8) 832x480, 5 s | 61.43 | 60.08 | -2.2% |
| minimax-h3-q4km 832x480, 5 s | 65.19 | 64.34 | -1.3% |
| minimax-h3-q4km 832x480, 10 s | 258.43 | 256.75 | -0.7% |
| minimax-h3-q4km 1344x768, 5 s | 451.16 | 450.42 | -0.2% |

Shared attention alone, ms a block (shared, silo): 14952 tokens 1044, 127; 28998 tokens 4662, 452; 37818 tokens 8387, 767; 73494 tokens 50924, 3184

Drift, INT8 832x480 5 s first and at the end: 249.0 s (213.2, 27.8), 14.3 GiB -> 250.3 s (214.2, 27.9), 14.3 GiB, +0.5%

## Beside nextsycl's Arc cards

Total (sampling, video decoder), 15 steps, the fox prompt; the B65 and B70 columns are nextsycl's own figures.

| Model | Clip | this card | B65 | B70 |
|---|---|---|---|---|
| INT8 | 832x480, 5 s | 249.0 s (213.2, 27.8) | 159.2 (132.5, 15.1) | 114.1 (86.5, 11.2) |
| INT8 | 832x480, 10 s | 637.0 s (572.2, 55.6) | 389.3 (342.8, 29.5) | 259.6 (222.8, 21.4) |
| INT8 | 1344x768, 5 s | 959.9 s (885.1, 65.5) | 567.0 (519.0, 34.5) | 368.0 (337.0, 24.6) |
| INT8 | 1344x768, 10 s | 3108.0 s (2965.8, 131.0) | 1686.2 (1605.2, 68.6) | 1091.0 (1031.1, 49.2) |
| Q6_K | 832x480, 5 s | 313.2 s (277.4, 27.7) | 221.9 (185.6, 15.0) | - |
| Q6_K | 832x480, 10 s | 760.1 s (695.2, 55.8) | 482.6 (442.6, 29.6) | - |
| Q6_K | 1344x768, 5 s | 1116.5 s (1041.9, 65.5) | 702.6 (648.0, 34.6) | - |
| Q6_K | 1344x768, 10 s | 3404.8 s (3262.5, 131.0) | 1965.4 (1870.6, 68.6) | - |
| Q4_K_M | 832x480, 5 s | 312.9 s (277.1, 27.7) | 215.2 (184.9, 15.0) | - |
| Q4_K_M | 832x480, 10 s | 758.2 s (693.8, 55.6) | 481.8 (440.8, 29.6) | - |
| Q4_K_M | 1344x768, 5 s | 1115.4 s (1041.4, 65.2) | 696.3 (645.3, 34.6) | - |
| Q4_K_M | 1344x768, 10 s | 3398.9 s (3257.0, 131.0) | 1925.4 (1844.3, 68.5) | - |
| Ref2VA | 832x480, 5 s | 273.2 s (232.1, 27.8) | 176.9 (142.5, 15.1) | - |
| Ref2VA | 832x480, 10 s | 666.1 s (596.7, 55.5) | 416.5 (359.4, 29.7) | - |
| Ref2VA | 1344x768, 5 s | 1002.2 s (922.2, 65.3) | 599.2 (542.8, 34.5) | - |
| Ref2VA | 1344x768, 10 s | 3112.1 s (2964.6, 131.4) | 1768.5 (1667.4, 69.0) | - |

## P-H3-Image (Q4_K_M, 8 steps, the second picture of n = 2)

| Size | before: steps / rest / picture | after | faster | peak GiB |
|---|---|---|---|---|
| 1024 x 1024 | 11.90 / 1.26 / 13.16 s | 8.50 / 0.86 / 9.36 s | 1.41x | 14.1 |
| 2048 x 2048 | 66.35 / 6.15 / 72.50 s | 34.47 / 4.16 / 38.63 s | 1.88x | 14.1 |
| 2912 x 2912 | 191.59 / 11.46 / 203.05 s | 70.99 / 7.75 / 78.74 s | 2.58x | 14.1 |

Read with care: one run a cell. The first cell was repeated at the end of the queue and came within 0.5%. The "before" at 1344x768,
10 s rests on one block timed with the shared attention (50.9 s a block). Ref2VA's reference picture is one we made with
P-H3-Image at 896x512. In the three fox clips at 1344x768, 10 s the sound drops sharply above about 12.9 kHz; why is not known.
No clip was judged by ear.

## Not done

- **The INT8 products** are cuBLASLt's at about 100 TOPS on this card, 60% of an INT8 block at 8,192 tokens. Nothing here
  beats them.
- **A GGUF's matrices run in bfloat16.** Run as INT8 they would be about 1.5x faster, at INT8's error on top of Q4_K's.
