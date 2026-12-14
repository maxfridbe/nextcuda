# MPEG-Diffusion on nextcuda: H3 at half resolution, then full resolution on the subject

MPEG-Diffusion (Menn et al., arXiv 2611.12069) renders the part of a clip that matters at full resolution and the rest at
half. Ported from nextsycl's `docs/ports/mpeg-diffusion.md`, itself a port of scrya-com/mpeg-diffusion (Apache-2.0) with the
weights of johndpope/MiniMax-H3-MPEG-Diffusion (MiniMax H3 Community License). Upstream calls it research code.

Model: `minimax-h3-mpeg`, the `minimax-h3` card's int8 denoiser with two small files. Engine name in `video.generate`: `MPEG`.

**State: written and unit-tested; not run on a card yet.**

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
- **Not yet checked**: everything on the card - the gathered and expanded keys, both attentions, the switch, whole clips.
