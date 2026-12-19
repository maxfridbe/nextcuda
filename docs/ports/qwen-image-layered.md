# Qwen-Image-Layered (`qwen-image-layered-q4km`)

Qwen's Qwen-Image-Layered (Apache-2.0): one picture in, N RGBA layers out (background, objects, text) that
recomposite to it. nextsycl's port (`image/qwenimagelayered` there, its docs/ports/qwen-image-layered.md) is the
reference this one follows for the pipeline; the engine here is built on what nextcuda already ran:

| part | here |
|---|---|
| transformer | Qwen-Image 2512's MMDiT (`image/qwenimage21/src/q2512/dit.rs`): the same 60 blocks, its blocks on the card while they fit and streamed from pinned host memory after; plus the `addition_t_embedding` row 0 and `velocity_at` (the image tokens' RoPE positions given, the first n_out rows answered) |
| positions | `layered::positions`: layers + 1 noise frames at frame 0.., the picture's frame at -1, rows and columns centred; text from max(h/2, w/2, layers + 1) |
| schedule | linspace(1, 0) shifted linearly by mu = sqrt(picture tokens / 256); Euler; true guidance 4 with each token's norm put back (`cfg_rescale`) |
| text encoder | Qwen2.5-VL 7B as the GGUF Qwen-Image 2512 uses (Qwen-Image-Layered's text_encoder files are byte for byte Qwen-Image's), streamed a layer at a time |
| VAE | 2512's Wan VAE reader taking diffusers' names (`diffusers_name`) and 4 channels: RGBA in, RGBA out |
| caption | not in the engine: the Qwen2.5-VL captioner does not fit beside the transformer on a 12 GB card. image.layers on the front door asks a describer that reads pictures (image.describe, target qwen-image) when no prompt is given |

## Checked on the RTX 5070 (2026-12-19)

- 640 px, 4 layers, the caption given, 20 steps (`nextcuda image layers`): 34 of 60 blocks on the card (6.3 GiB), 26
  streamed; 9 s a step (two passes over 9,600 image tokens); 205 s in all; card peak 8.5 GiB; no Xid. A made-up scene
  came apart as: sky; sun, cloud and a hill outline; hills; the house and the word HELLO. The layers recomposite to the
  picture.
- Through the platform (New layered image): a poster drawn by z-image-turbo on hardac1, split here at 50 steps in
  about 8 minutes (10 s a step): sky; field, sun, clouds and the title; barn and fence; the crow alone.
- No prompt: the describer wrote the caption, then the split ran (508 s at 50 steps, the describer included).

Not compared stage by stage against the reference (nextsycl's dumps); the layers are judged by eye and by recomposition.

## Left

- Speed: every step copies the 26 streamed blocks over PCIe twice; a 1024 px or 8-layer request needs more of the
  activations' room (`NC_QIL_RESERVE_GIB`) and streams more. The second card (3060) is unused by this engine.
- The Q8_0 card (nextsycl's int8 path) is not offered here: its transformer is 21 GB.
