# MOSS-SoundEffect v2.0

A sound effect from a **description** (`instructions`), `seconds` long (0.1 to 30; 10 when not said), 48 kHz mono.
English or Chinese. It was trained on environmental, urban, creature and human-action sounds and short musical or
percussive clips - not speech or songs.

## The description

One or two plain sentences of what is heard, the way a caption describes a recording: the source, the action, the
place and its acoustics. `A dog barking loudly in a park.` `Heavy rain on a tin roof with distant thunder.`
`A single leather boot steps firmly onto a damp stone floor.` `暴雨倾盆，远处雷声隆隆。` The engine adds the length
(` duration: 10.0s`) itself.

## Length and time

The model always denoises 30 s and the clip is cut to the length asked; the length is also in its prompt, so it
fills the rest with quiet. Every length costs the same (about 35 s on a laptop A5000 at the default 100 steps).

## Settings

| setting | what |
|---|---|
| `steps` | flow-match steps (100; fewer is faster and rougher - 50 is usually fine) |
| `cfg` | guidance against the negative prompt (4.0; 1: none, and half the time) |
| `seed` | the noise (the same seed and settings give the same sound) |
| option `negative` | what it should not sound like (the empty prompt when not given, as the reference) |
| option `shift` | the schedule's shift (5) |
