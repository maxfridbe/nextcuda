# Pixal3D: pictures of one object to a textured mesh that follows them

Pixal3D is TRELLIS.2 with pixel-aligned conditioning: besides the picture's global tokens, every voxel reads the
DINOv3 features at the point where it projects into the picture. The shape therefore keeps the picture's
silhouette and proportions closely; a side no picture shows is invented.

**Give it one picture of one object, or its front, left, back and right sides** (`--opt-multiview views`: better by far
than one picture, whose hidden sides are guesses), as for TRELLIS.2 (a transparent background is the outline; an opaque one is
cut out by BiRefNet). The object is squared with a tenth to spare. The picture is taken as seen by a camera in
front of the object - set its horizontal field of view when you know it, or let MoGe-2 estimate it:

| setting | default | what it does |
|---|---|---|
| `--opt-fov DEGREES` | 49.1 (Blender's 35 mm lens) | the picture's horizontal field of view; small values (10-20) for orthographic-looking product shots and renders, 50-70 for phone photos. A wrong value bends the shape |
| `--opt-fov auto` | off | MoGe-2 estimates the field of view from the picture, as Pixal3D's own pipeline does (needs the card's optional `moge` file; drawn or rendered views it often reads wrongly; **MoGe-2's weights are CC BY-NC-SA 4.0, non-commercial**); with several views it estimates each and takes the median |
| `--opt-naf` | off | for photos or renders of one object that agree to the pixel (views drawn one by one do not: their details smear and round shapes come out in facets): NAF, the learned image-guided upsampler the shape and texture stages were trained with: finer pixel-aligned detail (thin parts, sharp texture edges). Without it both halves of those stages' features are the 16-pixel patches (needs the optional `naf` file) |
| `--opt-multiview views` / `N` | off | the official multi-view flows: `views` = the request's pictures (each with its side: front, left = the object's left side, back, right, or an azimuth in degrees; the first is the main view), `N` = the one picture is a turnaround sheet of N panels side by side, left to right, front first (needs the optional `*_mv` files) |
| `--opt-raw-colours` | off | the model's own colours. By default each paint's hue and saturation are matched to what the pictures show of it, and a paint they have brighter is brightened (the flows know colours only roughly: brass came out copper) |
| `--opt-raw-detail` | off | the model's own fine detail. By default faces, lettering, brick and the like are taken from the pictures where they show the surface plainly |
| `--opt-azimuths A,B,...` | the sides, else evenly spaced | multiview: each view's azimuth in degrees (90 sees the object's left side) |
| `resolution` | 1024 | 1024: the cascade; 1536: Pixal3D's 1536 cascade (stepping down by 128 while the second pass passes `max-tokens`) |
| `faces`, `texture_size`, `steps`, `cfg`, `seed` | as TRELLIS.2 | |

```sh
nextcuda model3d gen helmet.png --model pixal3d --opt-fov 30 --seed 42 --out helmet.glb
nextcuda model3d gen helmet.png --model pixal3d --opt-fov auto --opt-naf --resolution 1536
nextcuda model3d gen sheet.png --model pixal3d --opt-multiview 4 --opt-fov 20
nextcuda model3d gen front.png:front left.png:left back.png:back --model pixal3d --opt-multiview views
```

The GLB faces the picture along +z, y up. Several views must show the object at one scale and height (a turnaround
sheet's panels, renders of one camera rig): each is cut out and squared around its box at the views' common extent.
The field of view applies to every view.


Time on an RTX 5070: 33-90 s for most objects, up to about 4 minutes for one that fills the grid (a pickup from its front
alone); four views 40-112 s. An RTX 3060 takes a little over twice as long. Memory 3-7 GiB at 1024, up to 10 at 1536.
