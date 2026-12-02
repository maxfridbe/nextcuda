# Prompting Nemotron-Labs-Image

The model was trained on detailed descriptions: say what is in the picture, how many, their colours, any text it shows
(in quotes), the shapes, sizes and textures, where things are relative to each other, and the background. The release's
system prompt asks for exactly that, and the user turn starts with the size ("Generate a 1024x1024 image."): the engine
writes both for you - send the description alone.

- Sizes: 1024x1024, 1184x880, 1248x832 or 880x1184 are the release's; any multiple of 16 works within 4,256 codes.
- Temperature 0.9 is the release's; lower gives plainer, safer pictures, 0 always takes the likeliest code.
- Text in pictures: put the exact words in quotes and say where they go.
- There is no negative prompt and no guidance scale.
