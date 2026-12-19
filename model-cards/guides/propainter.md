# Video inpainting

`video.inpaint` takes what a mask covers out of a clip and fills it from what the rest of the clip shows (ProPainter:
flow-guided propagation, then a sparse video transformer). A job of the image queue (`image.status`, `image.cancel`);
the box's page `/open/propainter` does the same with a mask painted on the first frame.

| model | | |
|---|---|---|
| `propainter` | ProPainter v0.1.0, S-Lab License 1.0: non-commercial | object removal and video completion |

```json
{"video": "data:video/mp4;base64,...", "mask": "data:image/png;base64,...", "crop": "0,400,1024,800"}
```

- `video`: the clip as base64 or a data: URL, or `path` (a clip on the box).
- `mask`: one picture for every frame, or `mask_video` / `mask_path`: a grey clip frame for frame. Non-zero is removed.
- `crop` `X,Y,W,H`: the region that goes through the model (default: the mask's bounds and 64 pixels round them, or
  the whole frame for a mask clip); the rest of each frame is the source's.
- The engine's options: `subvideo_length` (80), `neighbor_length` (10), `ref_stride` (10), `raft_iter` (20),
  `mask_dilation`.
- The answer: an MP4 (H.264, the source's sound copied), linked or as base64, with `width`, `height`, `frames`, `fps`.
- About 0.94 s a frame for a 1024 x 800 region on an RTX 5070, peaking near 9 GB; a long clip runs as a stream in
  constant memory. On the command line: `nextcuda image inpaint-clip IN.mp4 MASK.mkv OUT.mov`.
