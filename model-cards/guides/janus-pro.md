# Prompting Janus-Pro-7B (pictures)

Janus-Pro writes a picture as 576 tokens (24 x 24, raster order) from a short description, then decodes them to
384 x 384. It follows plain English descriptions: the subject, the setting, the style.

- **Describe the picture**, not a conversation: "a red fox sitting in a snowy forest, digital art".
- **Style words help**: "digital art", "oil painting", "watercolor", "photo", "synthwave", "flat vector illustration".
- **Cover art**: say "album cover art" or "book cover" and the main motif; it does not spell text reliably.
- **Guidance** (cfg) 5 is the release's; lower (3) is looser and more varied, higher (7-8) follows the words harder.
- **Size**: 384 x 384 only; for 512 or larger, upscale the picture (image.upscale: Real-ESRGAN 2x / 4x).
- Each seed gives another picture; `n` up to 4 makes several in one pass (about 6 s a picture instead of 8).
