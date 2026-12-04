# ProPainter on nextcuda: the port's record

ProPainter (sczhou/ProPainter @ 3267825, ICCV 2023; code and weights under the S-Lab License 1.0: **non-commercial**)
as the image engine `propainter` (`image/propainter`, `kernels/image/propainter/pp.cu`), on the official v0.1.0
release's three checkpoints (`model-cards/image/propainter.yml`). Video inpainting: what a mask video covers is taken
out of a clip and filled from what the rest of the clip shows. Ported from `inference_propainter.py` (the
video_inpainting path and its long-video schedule), `model/propainter.py` (InpaintGenerator, the bidirectional
propagation, DeformableAlignment), `model/recurrent_flow_completion.py`, `model/modules/sparse_transformer.py`,
`model/modules/flow_comp_raft.py` and `RAFT/` (raft.py, extractor.py, update.py, corr.py), with torchvision's
`deform_conv2d` and PyTorch's `grid_sample` / `interpolate` read for the kernels that stand in for them. No
third-party code is in the port.

## What runs

| stage | where | how |
|---|---|---|
| masks | host | scipy's binary_dilation (cross), 4 steps; the flow masks and the dilated masks are the same at the default |
| flow | GPU | RAFT ("things"), float32: each frame's feature (instance norm) and context (batch norm folded at load) encoders once, serving both of its pairs and both directions; the all-pairs correlation / 16 by cuBLAS, a 4-level pyramid, 20 iterations of the motion encoder and the separable ConvGRU; the mask head and the convex upsampling at the last iteration only (its output is used there only) |
| flow completion | GPU | sub-videos of 80 flows with 5 of context each side (the script's), forward and the reversed backward one at a time: the (1, 5, 5) replicate-padded downsample, P3D blocks ((1, 3, 3) conv + a (3, 1, 1) temporal conv, dilation 2), dilated convs, the second-order deformable propagation (torchvision's modulated deform_conv2d columns, 16 groups), the decoders; combined with the measured flow outside the masks |
| image propagation | GPU | sub-videos of 80 frames with 10 of context: backward then forward, nearest-neighbour warps where the flow is consistent both ways (fbConsistencyCheck), the masks updated |
| windows | GPU | every 5th frame: 11 local frames + up to 7 references 10 apart (c - 40 .. c + 30); the encoder (its grouped layers fed the 256-channel feature again), the learnable feature propagation at H/4 (deformable alignment with the flow added to its offsets), soft split (7 x 7 patches, stride 3, 512 wide), 8 blocks of temporal sparse window attention (5 x 9 windows: a window with masked tokens attends over every other frame's window, its 4 rolled neighbour sets and the 4 x 4-pooled tokens - nsd's attention_qk; the rest within their own frame - attention_batch) and the fusion feed-forward (fold / normalize / unfold), soft composition, the decoder, tanh |
| composition | host | inference_propainter.py's: the prediction's bytes (truncated) inside the dilated mask, the original outside; a frame two windows make is their average, truncated, in window order |

Everything is channels-last float32 (the script's default precision); convolutions are an unfolding into columns and
one cuBLAS product (`nsd_linear`, float32, no TF32), the weights reordered at load to the columns' (ky, kx, c) order.

**A stream.** The script holds the whole clip; each of its steps reads only nearby frames, so `pipeline.rs` runs each
step as soon as what it reads is in (or the clip has ended, whose end clamps the ranges) and lets a frame out once the
last window over it is done. The output is the script's whole-clip output frame for frame, holding a few hundred
frames on the host: a 25,000-frame clip runs in constant memory.

## Checked

Against the official code on the CPU in float32 (`reference/propainter/ref.py`; `nextcuda image check DUMP --model
propainter --set subvideo_length=20`): a 40-frame clip of the target footage (C0013 at 330 s, the bottom-left crop at
half size, 512 x 400) with its mask, `--subvideo_length 20` so the long-video schedule (several completion and
propagation sub-videos, references) runs.

| stage | rel | max abs |
|---|---|---|
| RAFT feature maps (frames 0, 1) | 1.0e-6 | 1.5e-5 |
| RAFT context | 8.7e-7 | 2.0e-5 |
| RAFT first update, its upsampled flow | 2.3e-6, 8.5e-6 | 5.8e-7, 1.7e-5 |
| RAFT flows after 20 iterations (all 39 pairs) | 1.4e-4 / 9.4e-5 | 4.7e-3 |
| flow completion (its first layer from those flows; the network) | 5.3e-5 .. 6.6e-4 | 7.0e-3 |
| completed flows | 4.4e-4 / 9.2e-5 | 7.0e-3 |
| updated frames (nearest-neighbour propagation) | 9.1e-4 | 0.69 (a pixel taken from the next one over) |
| windows 0 and 1: encoder, propagation, soft split, transformer blocks 0 and 7, composition, decoder | 9.8e-7 .. 2.7e-5 | 2.0e-5 .. 2.1e-3 |
| finished frames (bytes) | 95,945 of 24,576,000 differ (0.4%), 14 by more than 2, at most by 3 | |

RAFT's 20 iterations take the 1e-6 differences of its encoders to 1e-4 in the final flow (the same happens between
PyTorch on the CPU and on a card); everything after the flow inherits that, and the nearest-neighbour propagation turns
it into a different source pixel here and there. The generator, from the same inputs, agrees to 1e-6 .. 1e-5.

## Speed and memory

The target footage: a 1024 x 800 crop of 2560 x 1440 frames (a school play, an audience member in the bottom-left
corner to remove), 200 frames, on the RTX 5070, `NC_PROPAINTER_PROFILE=1` (seconds a frame):

| | RAFT | completion | propagation | windows | total |
|---|---|---|---|---|---|
| float32, first version | 0.37 | 0.12 | 0.03 | 0.79 | 1.31 |
| half-precision products (`NC_PROPAINTER_PRECISION=half`, the default) | 0.37 | 0.12 | 0.03 | 0.79 | 1.31 -> 1.04 after the next two |
| + each frame's encoder features made once (host cache), a kernel for the 45-token windows (70 -> 11 ms a block), FlashAttention-2 in half for the masked windows | 0.36 | 0.12 | 0.03 | 0.51 | 1.04 |
| + RAFT's correlation in half, convz / convr as one product, no waits in its loop; the rolled keys from a table | 0.32 | 0.11 | 0.04 | 0.47 | 0.94 |

Half precision against the reference (the check above): flows rel 7e-3 (at most 0.23 px), the transformer 8e-3, the
finished frames 2.6% of bytes different, at most by 8 - the script's own --fp16 differs from its float32 as much.
Memory: the large activations are allocations of their own, freed at their last use (Ctx::t), and the 2-D decoders
run a few frames at a time; a 1024 x 800 clip peaks at about 9 GB on the 12 GB card (an 85-frame completion
sub-video's first layers are 2.4 GB each in float32).

What is left: RAFT's 20 iterations are 0.15 s a flow (68 GFLOP an iteration, far below the tensor cores' rate: the
unfolded columns and ~40 launches an iteration), and a window's soft split, feed-forward and decoder at full size.

## Serving it

- **The page:** a server running propainter serves `wfe/inpaint` (the box's home page: the model's "open", `/open/propainter`).
  Drop a clip, paint over what to remove on its first frame (or give a mask picture, or a mask clip frame for frame),
  "Remove it": the frames done as it goes, then the source and the result side by side and a download.
- **The API:** `video.inpaint` on the front door - a job of the image queue (`image.status`, `image.cancel`), the clip
  as base64 or `file` (a clip made here), `mask` (a picture for every frame) or `mask_video`, `crop`, the engine's
  options; the image server's `/internal_api/videos/inpaint` does the work. Only the region round the mask (the mask
  picture's bounds plus 64 pixels, or `crop`) goes through the model; the rest of each frame is the source's, the audio
  copied. `nextcuda rpc video.inpaint @body.json` calls it from the box.
- **Demos** (the official repository's inputs): `running_car.mp4` with `mask_square.png` (video completion: 292 frames
  at 972 x 540, a 760 x 504 region, 125 s on the 5070; a painted stroke's 392 x 192 region, 26 s), and `bmx-trees`
  with its masks as a mask clip (object removal: the rider gone, 80 frames at 432 x 240 in 9.3 s).

## Quality on footage it does not suit

ProPainter fills a hole from the frames where it is uncovered. A person sitting still for the whole clip leaves a
region the clip never shows: the official code and this port both make a blurred, blocky smear there. That footage
was filled with a generated clean plate instead (P-H3-Image's edit of one frame per camera position, the person's
outline blacked out), composited into the masks.
