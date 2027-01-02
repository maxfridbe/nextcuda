# Pixal3D on nextcuda: the port's record

Pixal3D (Tencent ARC, MIT) is TRELLIS.2 whose flows also read DINOv3 features at the point where each voxel projects into
the picture, so the mesh follows the picture. Ported from the user's nextsycl (`model3d/trellis2`, f234aa17, then
ac955e55's detail step, then 398f5fe9's colours and atlas); the engine is TRELLIS.2's (`model3d/trellis2`, `kernels/model3d/trellis2`). nextsycl's own
docs/ports/pixal3d.md has the model in full: the cameras, the multi-view flows, the colours, the mesh's repairs. How to
use it: model-cards/guides/pixal3d.md.

## Files

| | single picture | several views |
|---|---|---|
| `pixal3d` | Aero-Ex's Q8_0 flows | TencentARC's float32 flows, stored in Q8_0 |
| `pixal3d-bf16` | ChrisColeTech/Pixal3D-GGUF's bfloat16 flows | the same flows, stored in half |

- A float flow is held in half on the card whatever its file: 2.6 GiB, a Q8_0 one 1.5 GiB. One flow is loaded at a time.
- The multi-view flows come as 22 GB of float32. `tooling/pixal3d/multiview.sh MODELS_DIR f16` fetches them one by one and
  stores them in half (`nextcuda model3d flow-f16`): 11 GB, the same bits on the card. With `q8` they become Q8_0, 5.9 GB.
- NAF (`pixal3d/naf`) and MoGe-2 (`pixal3d/moge2`) are PyTorch files; the engine reads their tensors only and runs
  nothing in them.
- Keep the flows on a local disk that is cached: from the box's HDD share each bfloat16 flow takes 15-18 s to load, from
  the SSD 1-3 s.

## Against the reference

Upstream's own modules in PyTorch on the CPU, the same weights and inputs, on the 5070 (`nextcuda model3d check`);
relative RMS of the first calls:

| stage | one picture | four views |
|---|---|---|
| conditions (DINOv3 and its projection) | 2.5-3.0e-4 | 2.2-3.6e-4 |
| structure flow | 4.0e-4, 2.8e-4 | 6.6e-4, 3.1e-4 |
| shape flow, 512 | 6.2e-4, 4.0e-4 | 7.3e-4, 4.6e-4 |
| shape flow, 1024 | 6.0e-4, 3.9e-4 | |
| texture flow | 1.3e-3, 7.5e-4 | 1.3e-3, 7.5e-4 |

NAF: encoder 1.6e-6, map 1.2e-4. MoGe-2: points 1.1e-3, field of view 29.514 against 29.516 degrees. The cascade's
coordinates are identical at 1536 and 1280.

## Speed and memory

- **Attention.** The flows' attention made its table of scores in memory through cuBLAS. It is `nsd_flash_attention` now
  (kernels/diffusion/nsd_flash.inc), one fused kernel: a shape flow of 14,500 tokens spends 15.7 s in it instead of 51.7,
  with the same errors against the reference. TRELLIS.2 has it too.
- **Decoders.** The last up convolution's result was held whole beside what it is added to; it is added a block at a time.
  The truck (10.6 million voxels) peaks at 6.9 GiB, not 9.4.


Whole runs at seed 42, `--opt-fov 20`, 1024, 300,000 triangles, the flows on the SSD: seconds, and the process's peak on
the card in MiB (2027-01-02). "Four views" is front, left, back and right without NAF.

| RTX 5070 | one picture, Q8_0 | one picture, bf16 | four views, Q8_0 | four views, half |
|---|---|---|---|---|
| teapot | 78 s, 3,778 | 82 s, 4,244 | 60 s, 3,196 | 60 s, 3,960 |
| bonsai | 89 s, 5,836 | 92 s, 5,720 | 112 s, 5,702 | 116 s, 5,090 |
| pickup | 243 s, 6,856 | 247 s, 7,084 | 57 s, 4,138 | 64 s, 4,056 |
| house | 74 s, 3,922 | 86 s, 4,206 | 72 s, 3,396 | 73 s, 4,218 |
| knight | 33 s, 3,028 | 38 s, 3,676 | 40 s, 3,252 | 43 s, 3,780 |

- The 3060 takes the bf16 teapot in 196 s from one picture and 132 s from four.
- The time goes with the voxels the model draws: from its front alone the pickup came out as 34,600 tokens, from four
  views as 10,000.
- Looked at side by side, neither precision is the better one: each has subjects where it comes out a little better. So
  the smaller files are the card's.
- **1536** fits for the five tried, 66-348 s and up to 10,146 MiB (the bonsai), and showed no clear gain over 1024. The
  default token budget (49,152) steps only the pickup down. With 150,000 it ran out of memory in the shape decoder. At
  1024 the budget has no say.
- **NAF** costs the teapot 1 s with four views and the bonsai 7 s with one.
- **Field of view from MoGe-2.** With four views of the pickup it read 39, 42, 59 and 44 degrees and took 43. The mesh was
  worse than at 20: a washed-out fender, holes in the bed. Give the angle when it is known.

Against nextsycl's meshes at the same seed the quality is alike; the meshes are not the same ones. A small change in
rounding (another card, another kernel, another precision) makes another draw at the same seed. Judge a change on meshes
from one card.

## The pictures' detail, black patches and the atlas (2027-01-02)

nextsycl's 398f5fe9, its docs/ports/pixal3d.md has the reasons:

- **The detail step takes the model's light only.** It took the model's tint with it: a blue haze about a teapot's
  flowers, a pink cross on a knight's blue coat.
- **Black patches no picture shows** take the surface around them (`unseen.rs`), all but what faces down. A truck's bed stays
  black: it touches what a picture shows dark.
- **The atlas** (`crates/mesh`, every engine's): a chart's side that lies too steeply is a chart of its own; charts are
  joined and packed by their outline. Four views, seed 42, fov 20, the 5070, 300,000 triangles, 2048 pixels:

| | texels a unit | atlas covered | surface at under 1/5 of its texels | atlas step | bake |
|---|---|---|---|---|---|
| teapot | 965 -> 1,390 | 35 -> 74% | 0.19 -> 0.00% | 0.8 -> 2.0 s | 10.7 -> 11.3 s |
| bonsai | 363 -> 590 | 14 -> 38% | 0.04 -> 0.02% | 1.1 -> 3.8 s | 4.4 -> 13.3 s |
| truck | 616 -> 862 | 29 -> 57% | 0.07 -> 0.01% | 0.6 -> 6.3 s | 4.1 -> 7.7 s |
| house | 712 -> 1,000 | 34 -> 67% | 0.05 -> 0.00% | 0.6 -> 4.0 s | 4.5 -> 10.3 s |
| knight | 590 -> 951 | 15 -> 40% | 0.11 -> 0.04% | 1.0 -> 5.3 s | 7.1 -> 16.1 s |

The bake looks up a point of the decoded surface for each texel, and there are about twice as many. Other work shared the
processor during these runs, so the times are upper bounds.
