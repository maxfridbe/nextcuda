# MPEG-Diffusion on nextcuda: H3 at half resolution, then full resolution on the subject

MPEG-Diffusion (Menn et al., arXiv 2611.12069) renders the part of a clip that matters at full resolution and the rest at
half. Ported from nextsycl's `docs/ports/mpeg-diffusion.md`, itself a port of scrya-com/mpeg-diffusion (Apache-2.0) with the
weights of johndpope/MiniMax-H3-MPEG-Diffusion (MiniMax H3 Community License). Upstream calls it research code.

Model: `minimax-h3-mpeg`, the `minimax-h3` card's int8 denoiser with two small files. Engine name in `video.generate`: `MPEG`.

**State: runs on one card; clean at 832x448 in a 22-frame clip.** Judged from its first, middle and last frame. Longer clips and
keyframes at real sizes are not checked yet. Do not use small canvases: 448x256 comes out broken (last section).

## How it runs

1. **Half resolution**: 16 of 20 steps on the whole clip at half the width and height, by the unmodified model.
2. **The switch**: a linear head on block 25's states scores every token, and the region is what scores over a threshold. The
   clean estimate inside the region's box goes through the video VAE (decode, enlarge x2, encode) and is noised again.
3. **Two tracks**: 6 steps on one sequence of text, sound, the half-resolution clip and the region's full-resolution tokens.
   Text, sound and half-resolution rows attend to each other as in the base model. The region's rows attend to text, sound,
   themselves, and the half-resolution rows outside the region, each expanded to its four cells by fitted matrices.
4. **Paste**: both tracks are decoded, and the enlarged half-resolution frames go under the region with a 4-pixel ramp.

With fewer steps the switch and the last steps keep their shares: 10 steps are 8 + 3. `H3_MPEG_*` changes the settings
([environment.md](../environment.md)).

**On one card** (`crates/h3/src/mpeg.rs` `half`, `switch`, `rest`) the blocks are placed again between the parts: more of them
move to host memory for the switch's VAE, then as many as leave both tracks their buffers. They do not come back within the
run, so the two-track steps can stream more blocks than the half-resolution ones.

**The kernels**: the rows are picked by `nsd_moe_gather_rows`. The region's attention is a new form of the silo's kernel,
`ns_video_h3_silo_attention_over`: queries over another sequence's keys and values.

**Taken**: a prompt, a first and a last frame, guide clips, a first sound, and a soundtrack held as a keyframe. Width and height
are multiples of 64 (832x448, 1344x768).
**Refused**: reference pictures, clips and voices, ControlNet, masked runs, a kept soundtrack, a first latent, other samplers
and schedules, latent upscalers, pi-H3's adapter, the MoE experts, and more than one card.

## What was checked, and against what

- **Against upstream's own functions**: the region mask, the token lists, the positions, the layout and the last steps' noise
  levels, on fixed inputs that nextsycl recorded (`tests/data/mpeg_fixture.json`).
- **By unit tests**: the keyframes' split, the enlargement and the paste's ramp.
- **Against our own arithmetic in float64**, on the last block's raw queries, keys and values from the first two-track call of
  three 22-frame clips (448x256 with and without keyframes, 832x448): region scores within 3e-8 and the same region; gathered values bit-equal; gathered and
  expanded keys and values within 0.4%; the region's attention within 0.7% on the engine's own keys and values. From exact keys
  both attentions are 4-11% away. Keys rounded once to bfloat16 bring the first attention to 0.3% and 0.7% in the two clips without
  keyframes, so that is how strongly this layer answers to key rounding.
- **Against H3's own call**: the two-track call's half-resolution video and sound are exactly H3's, in the two 448x256 clips.
- **Not yet checked**: whole clips at real sizes, and the switch against a reference.

## Speed

832x448, 22 frames, 20 steps, one run each on an RTX A5000 Laptop: sampling 39.7 s (with a 2.4 s dump), plain H3 int8 37.7 s. **No gain
on a clip this short**: the switch takes 19.3 s of it, 15.0 s of that in the VAE encoder. The encoder needs about 1.9 s for each
256-pixel tile of 17 frames, so the switch grows with the clip's length and the region's box. Longer clips are not timed yet.

## Small canvases

H3 itself breaks at the half size of a small canvas. Differences between neighbouring latent pixels across token borders, over
those inside tokens (1.0: no seams), width / height:

| canvas | plain H3 int8 | MPEG's half-resolution track |
|---|---|---|
| 224x128 | 1.50 / 1.79 | 1.44 / 1.72 (a 448x256 clip) |
| 416x224 | 1.08 / 1.09 | 1.08 / 1.08 (an 832x448 clip) |
| 832x448 | 1.00 / 1.03 | - |

Same prompt and seed throughout. The plain 224x128 clip shows the same broken scene as the 448x256 MPEG clip. The region's
full-resolution track is at 1.00-1.04 in every clip.
