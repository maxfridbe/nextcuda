# Qwen-Image-Layered

`image.layers` takes one picture apart into transparent RGBA layers - the background, the objects, the text - each a
PNG at the working size that recomposites to the picture. A job like the other image methods (wait, reentrant_id,
label, image.status, image.cancel).

| model | | |
|---|---|---|
| `qwen-image-layered-q4km` | Qwen-Image-Layered (20B MMDiT) at Q4_K_M, Apache-2.0 | 2 to 10 layers (trained on 3 to 8) |

```json
{"image": "upload:up_1792400000_poster.png", "layers": 4, "prompt": "a red house on a green hill under a blue sky, the word HELLO"}
```

- `image`: PNG, JPEG or WebP as base64, a data: URL or `upload:<name>` (image.upload). Transparency is kept.
- `prompt`: what the picture shows. Without one, a describer that reads pictures writes it first (image.describe for
  the Qwen-Image family; the answer's `captioned` is true) - say it when you know it: it is faster and steers the split.
- `layers` (4), `steps` (50, 10-100), `cfg` (4, 1-20; 1 is one pass a step), `resolution` (640 or 1024: the picture is
  scaled to about that many pixels a side, its aspect kept, sides on the 16-pixel grid), `seed` (0), `negative_prompt`,
  `cfg_normalize` (true).
- The answer's `data`: the layers, **the bottom one first** (item 0 is the background), each `url` (the default) or
  `b64_json` with `width` and `height`; `caption`, `width`, `height`, `steps`, `seed`.
- Speed on an RTX 5070: the transformer's blocks that do not fit the 12 GB card stream from host memory every step,
  so a 50-step, 4-layer, 640 run takes minutes; fewer steps (20-30) are often enough.
