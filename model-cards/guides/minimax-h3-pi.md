# Prompting MiniMax H3 pi-H3 (2 or 4 steps, video with sound)

pi-H3 (Lakonik/pi-H3) is MiniMax H3 distilled to make a clip in 2 or 4 steps (`minimax-h3-pi-2step`,
`minimax-h3-pi-4step`). Write the prompt exactly as the MiniMax H3 guide says: the three fields, the shots, the dialogue
tags, the soundscape.

```
integrated_multimodal_description: [Shot 1] <style>, <composition> ... <actions, camera, dialogue on a timeline>

overall_soundscape: <the sounds of the scene>

non_diegetic_music: <a score, or "None.">
```

| Input | pi-H3 |
|---|---|
| a prompt, a first frame, a last frame | yes: what it was distilled for |
| reference pictures, clips, voices | no, refused: `minimax-h3-ref2va` |
| ControlNet, masked regeneration, another sampler, schedule or shift | no: the full models |
| motion guides, a carried sound, a soundtrack | they run as H3's keyframe rows; not checked |
| more LoRAs | they run beside the adapter's |

- The steps are the adapter's, 2 or 4, whatever the request says.
- Length and size as H3: 17k + 5 frames at 24 a second, sides multiples of 32.
- Upscaling: the frames do not come from latents, so the latent upscaler is skipped; the pixel upscaler works.
- A 2-step clip is a quick look; 4 steps hold detail and motion better; the full model is still the reference.
