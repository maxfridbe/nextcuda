# Prompting Cosmos3-Edge (NVIDIA's 4B world model: video and pictures)

Cosmos3-Edge makes a **silent** clip (or one picture) from a description of what is seen. It was trained on physical,
real-world footage - driving, robots, people and things moving under ordinary physics - and it is at its best there.

## Rules
- **Plain prose, present tense**: what the camera sees and how things move ("A red fox trots through fresh snow in a
  pine forest at dawn, its breath steaming."). One to a few sentences; no tags or sections.
- **Say the motion and the camera**: the model follows physical cause and effect ("rocks tumble down the slope and
  bounce across the road"); name the shot ("a dashcam view", "a static wide shot", "the camera pans left").
- **No sound**: Edge has no audio. Leave dialogue and music out.
- **A negative prompt** is read (guided sampling, cfg 6). With none, the model's recommended negative is used.
- **Sizes**: sides multiples of 32; trained at 256p and 480p. NVIDIA's served clip is 832 x 480, 121 frames at 24 fps
  (5 s), the most a 12 GB card takes; frames are 1 + 4k (9 to 241), 12 to 30 fps. Pictures: 640 x 640 at cfg 7.
- **A first frame** (`first_frame`, a picture in the clips directory) makes it image to video: the clip starts on it.
- **A source clip** (`source_clip`) makes it video to video: `keep first` holds its first five frames and makes the rest
  again; `keep last` carries it on from its end.
- **Steps**: 20 for clips (NVIDIA's), 35 for pictures; flow shift 12 for clips, 3 for pictures.

## Engine
`video.generate` with `engine: cosmos3` (its `video.engines.list` row). About 74 s for the 5 s 832 x 480 clip on an
RTX 5070; a picture in 2-3 s (`image.generate`, model `cosmos3-edge-image`).

## Example
> A dashcam view from a car driving along a winding mountain road on an overcast afternoon; ahead, loose rocks break
> from the cliff on the right, tumble down the slope and bounce across the asphalt as the car slows.
