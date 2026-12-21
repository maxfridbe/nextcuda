# Porting Cosmos3-Edge (NVIDIA) to nextcuda

Cosmos3-Edge is NVIDIA's 4B omni world model: one transformer that reads text and pictures and makes video, pictures
and robot or vehicle actions, with Wan 2.2's video VAE. This is the record of the port: what the model is, what each
mode does here, how it was checked against NVIDIA's own Diffusers and Transformers code, and what it costs on the
RTX 5070. Rust and CUDA, bfloat16 as the checkpoint is, on one card, nothing streamed.

The licence is OpenMDW 1.1 (permissive; commercial use allowed).

## The pieces

```text
  transformer  28 layers of 2,048 (16 query heads over 8 key/value heads of 128, squared-ReLU MLPs of 9,216, 3-D
               interleaved RoPE, theta 1e8), every layer twice: an understanding pathway (the text, causal; the
               reasoner's language model) and a generation pathway (the latents, full attention over the text's keys
               and its own). 5.25 GiB in bfloat16.
  VAE          Wan 2.2's (TI2V-5B): 48 channels, x16 in space (a 2 x 2 patchify, then three halvings), x4 in time,
               causal in time, run a chunk at a time with each convolution's two frames of the past. 1.31 GiB.
  sampler      diffusers' UniPC (bh2, order 2, flow sigmas, predict x0) over the pipeline's native flow schedule:
               linspace(0.999, 0, N + 1)[:-1] shifted by flow_shift, integer timesteps.
  reasoner     SigLIP2 (27 layers of 1,152, 16 heads of 72, patches of 16 px, a learned 16 x 16 position grid
               resized per picture) and a 2 x 2 projector into the understanding pathway, lm_head; a KV-cached decode.
```

Source: `crates/cosmos3` (`dit.rs` the transformer, `vae.rs`, `sched.rs`, `prompt.rs` the chat template and metadata
sentences, `rope.rs`, `action.rs` the action modes, `reason.rs` the reasoner, `gen.rs` a generation, `pool.rs`),
`kernels/diffusion/cosmos3.cu` (bfloat16 fused attention with GQA and a causal mask, squared ReLU, the VAE's channel
RMS norm and reshuffles), `kernels/video/cosmos3/silo` (the VAE's convolutions as an implicit GEMM), `video/cosmos3` (the video engine: generate, reason, check), `image/cosmos3` (text to
image), `reference/cosmos3` (the reference scripts), `model-cards/video/cosmos3-edge.yml`,
`model-cards/image/cosmos3-edge-image.yml`.

### The one structural change: the prompt runs once

The understanding pathway never attends to the latents, so the text's keys and values for the generation pathway
are the same at every step and in both guidance passes of a prompt. `Dit::prefill` runs the text once and keeps each
layer's keys (normalized by `k_norm_und_for_gen` and roped) and values; a step runs only the generation pathway over
the latent tokens. The reference reruns the whole text every pass - with NVIDIA's recommended negative prompt (3,519
tokens of JSON) that is most of its work.

## What it makes

| mode | given | job keys (`nextcuda video job generate`) | made |
|---|---|---|---|
| text to video | a prompt | `prompt`, `width`, `height`, `frames` or `seconds`, `fps`, `steps`, `cfg`, `shift`, `seed` | an .mp4 |
| image to video | a picture | `image` | the clip starts on it (latent frame 0 held) |
| video to video | a clip | `video`, `cond_frames` (default 0,1: the first 5 frames), `keep` first or last | the clip continued from its first frames |
| text to image | a prompt | the image engine (`nextcuda image gen --model cosmos3-edge-image`) | a PNG |
| forward dynamics | a first frame and actions | `action forward_dynamics`, `image`, `actions` (rows, or a JSON file), `chunk`, `domain`, `tier`, `view_point` | the video those actions make |
| inverse dynamics | a clip | `action inverse_dynamics`, `video`, `chunk`, `domain`, `tier` | the actions between its frames (`OUT.actions.json`) |
| policy | a first frame | `action policy`, `image`, `chunk`, `domain`, `tier` | the video and the actions |
| reasoning | a question, a picture | `nextcuda video job reason --prompt ... --image ... [--max_tokens --temperature --top_p --thinking 0]` | the answer (and its thinking) |

The prompt: the pipeline's metadata sentences are appended ("The video is 5.0 seconds long and is of 24 FPS. This
video is of 480x832 resolution.", the negative's inverse) unless `templates 0` - the default for a prompt that is
JSON (NVIDIA's examples upsample prompts to JSON and turn them off). With no negative prompt the engine uses the
model's recommended one (`assets/negative_prompt.json`), as NVIDIA's examples do; an action run's is empty. The
starting noise is PyTorch's CPU generator seeded with `seed` (nextcuda_diffusion::torch_rng), so a seed gives the
pipeline's starting latents exactly.

Sizes: sides multiples of 32; frames 1 + 4k. The model is trained at 256p and 480p, 12 to 30 fps, 50 to 150 frames;
NVIDIA's served defaults are 832 x 480, 121 frames at 24 fps, 20 steps, guidance 6, shift 12 for video and 640 x 640,
guidance 7, shift 3 for pictures. The action modes size their canvas from the resolution tier (256, 480, 704, 720) by
the input's aspect, downscaled and padded, the latents cropped back to the content after the encoder; they caption
the prompt as the JSON the action model was trained on. Embodiments: `av`, `camera_pose`, `pusht`, `umi`,
`bridge_orig_lerobot`, `droid_lerobot`, `robomind-franka`, `robomind-franka-dual`, `robomind-ur`, `galbot`,
`agibotworld`, `agibot_gear_gripper`, `agibot_gear_gripper_ext`, `fractal`, `hand_pose`.

Not here: sound (Edge has no sound head), the cosmos guardrail, prompt upsampling, the FP8 checkpoints, the reasoner
as a chat model on the OpenAI API (it is a job; the llm kind's engine contract is the next step), video input to the
reasoner.

## Checked against the reference

`reference/cosmos3/ref.py` runs NVIDIA's `Cosmos3OmniPipeline` (diffusers 0a0bdb3, bfloat16 on the RTX 5070) with
the model card's scheduler setup and dumps each stage; `nextcuda video job check --dir DIR` runs the same request and
compares. `ref_reason.py` does the same for the reasoner with transformers 5.27.1. RTX 5070, 2026-12-21:

| case | tokens | start latents | step 0 velocity (cond) | VAE alone (ref latents) | the end |
|---|---|---|---|---|---|
| text to video 448x256, 17 f, 4 steps | exact | exact | cos 0.99996 | 53.5 dB | latents cos 0.991, 24.7 dB |
| text to video 448x256, 33 f, 20 steps | exact | exact | cos 0.99996 | 46.1 dB | latents cos 0.992, 22.8 dB |
| image to video 448x256, 17 f, 8 steps | exact | rel 4e-3 | cos 0.99995 | 53.4 dB | 30.2 dB |
| video to video 448x256, 33 f, 8 steps | exact | rel 2e-3 | cos 0.99996 | 49.7 dB | 27.1 dB |
| text to image 640x640, 20 steps | exact | exact | cos 0.99996 | 52.8 dB | latents cos 0.984, 22.8 dB |
| forward dynamics (NVIDIA's UMI example) | exact | rel 2e-3 | cos 0.99995 | 60.1 dB | 54.7 dB |
| inverse dynamics (NVIDIA's AV example) | exact | rel 6e-3 | - | 60.1 dB | the 60 x 9 actions cos 0.999995 |
| reasoning (NVIDIA's example, greedy) | the 218 ids exact | - | - | - | image tokens cos 0.9994; the first 139 of 200 tokens the same |

The per-step latents agree to 3e-4 after the first step and drift apart slowly, faster at the last steps where the
sampler leans most on the prediction: bfloat16 rounding carried along a guided trajectory (guidance 6 multiplies the
two passes' differences), not a different sampler - the guided runs' pictures and clips are the reference's scene
with its details moved (a contact sheet against the reference's is the check by eye), the unguided action runs end
within 55 dB of it. The held frames' latents differ by the input's resampling (PIL's filters, not torchvision's).

## Speed and memory (RTX 5070)

| | nextcuda | Diffusers (reference) |
|---|---|---|
| image to video, 832x480, 121 frames, 20 steps (NVIDIA's example) | 73.8 s: prompts + denoise 56.8, VAE decode 17.0 (NS_SILO=0: 97.9 s, decode 40.9) | 97.4-102.0 s: denoise 66-75 (its model offload on: it does not fit beside the VAE's decode otherwise) |
| peak memory | 11.0 GiB at the decode | 8.9 GiB allocated (offloaded) |
| text to image 640x640, 35 steps | 2.3 s | - |
| reasoning (one picture, 218 prompt tokens) | 83 tokens/s | - |

A step of the official example is two generation passes over 12,090 latent tokens (1.4 s each).

The decode was the slow part. Through the shared `nsd_conv3d_ex` each convolution's windows are unfolded into a
matrix (im2col, an element a thread) and multiplied with cuBLAS: on the official example the unfolding alone was
23.3 s and the products 13.9 s of a 41 s decode (nsys). The silo (`kernels/video/cosmos3/silo/conv.cu`, started as a
copy of Qwen-Image 2.1's silo product) gathers the windows straight into shared memory as the product's A operand -
16 bytes a copy, each thread stepping its tap and channel through K rather than dividing them out of k at every load -
and multiplies on mma.sync m16n8k16 bfloat16 with float32 sums, the bias added before the one rounding. The weights
are reordered to [co, kt, kh, kw, ci] once at load (in place of the stored ones: no extra memory). It takes every
convolution with at least 32 channels in; the encoder's first (12 channels) and the 1 x 1 x 1 ones stay on the shared
kernels. 128 x 128 tiles of 4 warps and 3 stages were the fastest of nine shapes on a 49-frame decode (7.1 s; the
others 7.3-8.4 s). Decode 40.9 -> 17.0 s; the convolutions now 13 s of it.

Its numbers: each convolution against the shared one on a full decode, rel 2.7-3.4e-3 (one bfloat16 rounding: the
shared path rounds the product, then the sum with the bias); the VAE alone on the reference's final latents of the
official example, 121 x 480 x 832 against NVIDIA's frames, 51.40 dB (NS_SILO=0 51.73); the small cases 49.6-59.2 dB
(49.7-60.1). NS_SILO=0 turns it off.

Device buffers come from a pool (`pool.rs`): a free waits for the stream and cudaFree, and the VAE makes hundreds of
large temporaries a latent frame.
