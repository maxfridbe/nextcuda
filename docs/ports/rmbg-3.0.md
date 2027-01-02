# RMBG-3.0 (Bria) on nextcuda

Bria's background remover of November 2026 (briaai/RMBG-3.0; non-commercial, CC BY-NC 4.0). Not a segmentation net like
IS-Net or BiRefNet: it is Fibo 2.0, a few-step picture editor, trained to draw one edit - the alpha matte of the picture
it is given. `image.remove_background` with `"model": "rmbg-3.0"`; engine `image/rmbg3`, kernels `kernels/image/rmbg3`
and the foundation's (`nsd`, the Qwen3-VL vision tower).

## What runs

```text
picture --(Lanczos to the working size: about 1 megapixel, sides multiples of 16)--> FLUX.2 VAE --> clean tokens
        --(at most 768 a side)--> Qwen3-VL-4B with a fixed instruction, 12 of its layers tapped --> perceiver --> gist tokens
noise (seed 0) --> 4 Euler steps of the transformer over [gist | noisy | clean] --> FLUX.2 VAE --> grey --> Lanczos back
```

- **Transformer**: 44 Z-Image blocks of 3584 (28 heads), 2 refiners, a 2-layer perceiver; cross-attention to the gist at
  blocks 6, 14, 22, 30 and 38. Some 8,500 rows at a megapixel; the clean rows are given timestep 0. No guidance.
- **Encoder**: Qwen3-VL-4B, 35 of its 36 layers (the last tap is layer 35), its vision tower in bfloat16. The encoder sees
  the picture, so its output is the picture's own: nothing of it can be kept between pictures.
- **Schedule**: sigmas 1, .75, .5, .25 shifted exponentially; 256 tokens -> 0.5, 4096 -> 1.15 (diffusers' defaults; ComfyUI
  shifts by 1.15 as well, which is this at a megapixel).

## The weights, and int8

briaai/RMBG-3.0-Comfy (Bria's own repack, open): the transformer and the encoder in ComfyUI's `int8_convrot`, and the VAE.
Worked out from the files and ComfyUI's loader, and the foundation had it already (`nsd`'s int8 linear with a group of 256):

- a weight is int8 with a scale a row (`weight_scale`); its rows were turned, 256 inputs at a time, by the regular
  Hadamard matrix (the fourth Kronecker power of a 4 x 4 one, over 16; its own inverse);
- an input is turned the same way, brought to int8 a token (its largest value / 127), multiplied in integers, scaled back.

Turned back, every int8 matrix is its bf16 original within 1.0% (the worst: block 30's `cross_attention.to_v`). Fused
matrices (`attention.qkv`, `to_kv`, `w13`) are split as they are read; the feed-forward's 9536 is padded to 9728.

The gated briaai/Fibo-2.0-edit-turbo (the encoder, VAE and scheduler of the diffusers layout) is not needed: the repack
holds the same encoder and VAE, and the schedule is above.

## Checked

Against diffusers' own pipeline code in float32 with the int8 files' products done exactly (`reference/rmbg3/ref.py --int8`), Bria's
example picture (a dog in a kitchen, 1024 x 1024), by `nextcuda image check DIR --model rmbg-3.0 --gpu 0,1`. Each stage is
given the reference's own input; relative differences (L2):

| stage | ours to the reference | the reference's int8 to its bf16 |
|---|---|---|
| picture, patches, token ids, sigmas, noise | equal (1e-7) | |
| encoder, tapped layers 5 / 20 / 35 | 0.9% / 3.0% / 8.6% | 1.1% / 2.7% / 8.1% |
| VAE encoder | 0.08% | |
| perceiver (gist) | 0.26% | 0.60% |
| block 0 / 14 / 43 | 0.26% / 0.27% / 1.5% | 0.34% / 0.37% / 1.9% |
| velocity, steps 1 to 4 | 0.31, 0.32, 0.37, 0.50% | 0.38, 0.39, 0.48, 0.69% |
| VAE decoder | 0.03% | |
| **the matte, the whole way** | mean 0.010 of 255, 0.0006% of pixels more than 8 apart, at most 12 | mean 0.018, 0.027%, at most 41 |

The encoder's deep layers differ most, by as much as int8 itself moves them (a rounding that falls the other way early is
carried on); the matte does not show it. Ours to bf16: mean 0.018 of 255, 0.026% of pixels more than 8 apart, at most 37.

## Time and memory

On brainiac-nvidia, a picture of any size (the work is always about a megapixel):

| | |
|---|---|
| load | 12 s from the page cache, 18 s from the SSD |
| a picture | 12.1 s: 4 steps 8.4, VAE 0.95 + 1.9, encoder 0.8 (the first 12.7) |
| most memory | RTX 5070: 10.2 GiB (transformer); RTX 3060: 7.2 GiB (encoder, vision tower, VAE) |

IS-Net takes 0.1 s and 0.9 GiB, BiRefNet 0.36 s and 3.0 GiB. Everything stays in the cards' memory, nothing is streamed.
On one card it loads only where 17 GiB are free; otherwise it says so.

## Choices

- The whole picture is scaled to the working size and back. Upstream crops to the nearest aspect (up to a few per cent of
  the edges lost) and stretches the matte over the whole; here the matte lies on the picture to its edges.
- The noise is always seed 0: the same picture gives the same cut-out.
- The colours are the picture's own. Hair half see-through keeps a little of the old background's colour: no foreground
  colour is estimated (upstream does not either).
- It is never taken for a call that names no model, unless it is the only remover enabled: callers keep the cut-out, and
  the speed, they have.

## How it looks (fifteen hard pictures beside IS-Net and BiRefNet, 2027-01-02)

- Better than both: whiskers, curls, a bicycle's spokes on a brick wall, a chain-link fence (BiRefNet loses it), and a grey
  sculpture on a pale grey backdrop, whose books and plinth IS-Net drops in three views of four and BiRefNet in one.
- No better: glass. It is drawn solid, as the other two do; what is behind it stays in the cut-out.
- Worse: lettering on a photograph's black film edge was kept as part of the object. In a busy street with no one subject
  all three pick differently; this one left a flower basket half grey.
- The inside of an object is now and then 252 or 253 where it should be 255: not seen, but no test for exactly opaque holds.
