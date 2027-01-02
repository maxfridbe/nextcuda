# Background removal

`image.remove_background` keeps a picture's object and makes its background transparent: an RGBA PNG at the
picture's size (its own colours, the mask as straight alpha) and, with `"mask": true`, the 8-bit mask on its own.
A job like the other image methods (wait, reentrant_id, label, image.status).

| model | | |
|---|---|---|
| `birefnet` | BiRefNet (Swin-L), MIT | the best edges: hair, fur, thin parts |
| `isnet-general-use` | IS-Net general-use, rembg's default model | what rembg gives today |
| `rmbg-3.0` | Bria's RMBG-3.0 (a diffusion transformer that draws the matte), non-commercial | the finest: single hairs, spokes, the holes in a fence; about 12 s a picture and two cards |

```json
{"image": "upload:up_1792400000_chair.png", "model": "birefnet", "mask": true, "response_format": "url"}
```

- `image`: PNG, JPEG or WebP as base64, a data: URL or `upload:<name>` (image.upload).
- `response_format`: `b64_json` (default) or `url`.
- `model`: left out, the box's quick remover; `rmbg-3.0` only when it is named (or the only one on).
- `post_process_mask`: rembg's hardening, every pixel in or out. Leave it out with `rmbg-3.0`: its greys are what it is for.
- The answer's `data[0]`: `b64_json` or `url` (the RGBA picture), `width`, `height`, `model`, and with `mask`
  `mask_b64_json` or `mask_url`.
- rembg's own cut-out multiplies the colours by the mask; here they are kept (multiply RGB by A / 255 for rembg's bytes).
