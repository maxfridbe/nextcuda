# pi-H3 on nextcuda: MiniMax H3 in 2 or 4 steps

Lakonik/pi-H3 distils H3's FL2VA model to 2 or 4 steps (pi-Flow v2). Its DWD files also make the frames from the
denoiser's last hidden states, so H3's video decoder does not run. Ported from nextsycl's `docs/ports/pi-h3.md`.
Models: `minimax-h3-pi-2step`, `minimax-h3-pi-4step` (an adapter over the `minimax-h3` card's int8 denoiser).

## How it runs

- **The adapter** (`crates/h3/src/piflow.rs`) is laid over the int8 checkpoint before anything is read
  (`Checkpoint::overlay`): every block's AdaLN projection, the out, fc1 and fc2 matrices of blocks 46-49, and the final layer.
  Blocks load and stream as for the base. Its rank-64 LoRAs on blocks 0-45 run beside the int8 products.
- **The sampler**: Euler, no guidance, from the noise itself. Video noise levels 0.993767, 0.865340, 0 (2 steps) and
  0.996540, 0.964451, 0.899297, 0.695652, 0 (4 steps); the audio takes the same raw times through shift 3.
- **6 steps, our experiment** (`H3_PI_TRY_STEPS=6`, off by default): the 4-step adapter on 6 steps of the same formula, with the
  same start, shifts and last-step size. No 6-step adapter exists. LakonLab did not make or test this, and the adapter was
  not distilled for it, so better pictures are a hope, not a given. No other count is accepted.
- **The DWD head** (`crates/h3/src/dwd.rs`): 8 decoder layers with windowed attention, on the kernels the engine had. Its
  layers are on the card for the decode only.
- **Refused**: reference pictures, clips and voices, ControlNet, masked runs, and the MoE experts (the adapter's LoRAs were
  distilled on the dense layers the experts replace). The steps are the adapter's, or the experiment's 6.

Not ported: the files that use H3's video decoder, and pi-H3 over the Ref2VA denoiser.

## What was checked, and against what

**Checked against our own arithmetic, not against LakonLab's code.** No reference run of pi-H3 exists for this engine. Our
checks are float64 arithmetic written from the published formulas and the weight files, each stage fed the engine's own
input to it. They show that the engine computes what we believe the model is; they cannot show that this belief is right.

One small clip for each adapter (448x256, 22 frames); blocks 0, 15, 25, 34, 45 and 49 of the first step, every stage:

| Stage | Worst relative error | Lowest cosine |
|---|---|---|
| norms with AdaLN scale and shift | 1.66e-3 | 0.9999986 |
| qkv | 1.66e-3 | 0.9999986 |
| out, fc1, fc2 (with the LoRAs) | 2.36e-3 | 0.9999972 |
| the final layer, video and sound | 3.4e-7 | 1.0000000 |
| each block's two additions to the stream | 1.0e-1 | 0.995 |
| the DWD head's frames, 2 steps / 4 steps, PSNR | | 64.8 dB / 64.5 dB |

The additions are read back as the difference of two bfloat16 numbers of up to 2 million, so in the middle blocks most of their
error is rounding. Tested on the 2-step clip: over 99.997% of the values are bit for bit the rounded float64 sum.

Not checked this way: the attention itself (the same kernel as the base model's), the text encoder, and the sound decoder.

Also on the card:

- **First and last frame**, 768x576, 5 s: the ends match the given pictures at 28.2 and 30.3 dB (2 steps), 29.6 and 31.0 dB
  (4 steps). A wrong picture gives 14 dB.
- **The other H3 models are unchanged**: INT8 and Q4_K_M latents are bit for bit those of the build before this port, on one
  small clip each. Q6_K and Ref2VA were not compared.
- **Pictures**: viewed as stills only. The user found 2 steps not good enough to use. The 6-step experiment looks
  over-sharpened (a bumpy coat, clumped hair), so it stays off by default and 4 steps is the one to use.
- **Sound**: not judged by ear.

**nextsycl's parity, quoted.** nextsycl ran LakonLab's own code on the CPU in float32 and compared its engine with it
(448x256, 22 frames, on a B65). These are nextsycl's results, for nextsycl's engine:

| Stage | 2 steps | 4 steps |
|---|---|---|
| step 1 velocity, cosine | 0.99569 | 0.99660 |
| the DWD head on the reference's hidden states, PSNR | 66.6 dB | 65.7 dB |
| the frames, end to end, PSNR | 25.4 dB | 27.9 dB |

## Speed

Measured on the RTX A5000 Laptop (16 GB), blocks streamed, a first and a last frame given; the whole clip with the engine
loaded. Other work shared the CPU during some of these runs, so small differences between rows mean nothing. The 6-step row is
the experiment.

| Steps | Size | Clip | Whole clip | For 1 s of video | Per step | Card peak |
|---|---|---|---|---|---|---|
| 2 | 832x480 | 10 s | 105.4 s | 10.4 s | 42.2 s | 13.0 GiB |
| 2 | 832x480 | 12 s | 136.5 s | 11.1 s | 57.5 s | 13.4 GiB |
| 2 | 832x480 | 15 s | 182.2 s | 12.1 s | 79.5 s | 13.9 GiB |
| 2 | 1344x768 | 10 s | 477.7 s | 47.2 s | 219.1 s | 14.9 GiB |
| 2 | 1344x768 | 12 s | 665.2 s | 54.3 s | 311.2 s | 14.9 GiB |
| 4 | 832x480 | 10 s | 191.1 s | 18.9 s | 42.7 s | 13.1 GiB |
| 4 | 832x480 | 12 s | 251.5 s | 20.5 s | 57.5 s | 13.4 GiB |
| 4 | 832x480 | 15 s | 341.3 s | 22.6 s | 79.5 s | 13.9 GiB |
| 4 | 1024x576 | 10 s | 344.1 s | 34.0 s | 79.9 s | 14.0 GiB |
| 4 | 1024x576 | 12 s | 467.2 s | 38.1 s | 110.2 s | 14.6 GiB |
| 4 | 1024x576 | 15 s | 657.3 s | 43.6 s | 157.1 s | 15.0 GiB |
| 4 | 1344x768 | 10 s | 923.0 s | 91.2 s | 220.9 s | 15.1 GiB |
| 4 | 1344x768 | 12 s | 1275.4 s | 104.1 s | 308.2 s | 14.9 GiB |
| 6 | 832x480 | 10 s | 277.6 s | 27.4 s | 42.8 s | 13.1 GiB |
