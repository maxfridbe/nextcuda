# Model cards

One YAML file a model, `<kind>/<id>.yml` (kind: `llm`, `image`, `video`, `audio`, `lora`): everything nextsycl knows
about a model it offers, read when it is needed - not built into the program. `nextsycl models search` lists the
cards, `nextsycl models pull <id>` downloads a card's files, checks them and registers the model with the card's
settings; the front door's `describePromptGuideMD` answers with the card's guide. A release carries this folder
beside the program; `NS_MODEL_CARDS` names another one. A new model is a new card: no code changes unless its
architecture is new (an engine: CONTRIBUTING.md).

```yaml
# Qwen3.8-27B UD-Q4_K_M (4-bit; the B70, 128K + 32K)
id: qwen3.8-27b-q4              # the file's name; what the registry, the API and the CLI call it
kind: llm                       # the file's folder
arch: qwen35                    # the engine that runs it (GGUF general.architecture, or the engine's ARCH)
title: Qwen3.8-27B UD-Q4_K_M (4-bit; the B70, 128K + 32K)
license: apache-2.0             # the licence of the weights it downloads (an SPDX id, else a short name)
commercial: true                # false only when that licence forbids commercial use: the pages tag the model "non-commercial"
license_note: 'A sentence.'     # optional: the conditions a commercial licence puts on use (territories, user or revenue limits, a notice)
about: Qwen's dense Qwen3.8 27B ...
summary: Qwen3.8-27B at IQ3_S ...   # two sentences for people choosing a model (below: Summary)
gpus: '0'                       # the GPUs it loads on: '0', '1', '0,1', or 'all' (weakest first)
vram_gib: 29.0                  # its memory on each card when it runs, as measured (the front door keeps the card
                                #   free for it before it has measured the model itself; else from the files' sizes)
headroom_gib: 3.3               # optional: of vram_gib, the working memory beyond the weights (KV for its context, arenas,
                                #   a song's or an image's activations) - the front door shows it apart (else: vram_gib less
                                #   the files' share of the card; none when the files do not all sit on the card)
split: true                     # optional (picture, sound): one server takes every card of gpus - the one it is started on
                                #   first, with vram_gib there - so each must have the room before it starts
split_vram_gib: 7.2             # optional, with split: its memory on each card but the first (else planned as vram_gib)
ctx: 131072,32768               # llm: each session's context, or `max` / `max:N`: one session of the most the load leaves room for, at most the model's context (and N) - engines that plan so: inkling2
tools: true                     # llm: tool calls offered to it (false: dropped)
tasks: true                     # llm: a front end's background tasks (titles, tags) accepted
env: {}                         # settings its engine reads; '{role}' is that file's path once pulled
silo:                           # its tuned kernels (CONTRIBUTING rule 5): kernels/<kind>/<name>/silo, built as
  name: qwen35                  #   dist/silo/libnextcuda-<name>.so (default: the architecture's own, when built)
  required: true                # no load without it (default false: the shared kernels for what it lacks)
  variant: none                 # a variant on every GPU, or none (default: each GPU takes the one its match fits)
files:                          # by role: a file defined here, or another card's file by its key
  model:
    key: q27-q4                 # the file's id among all cards (a file is downloaded once, defined once)
    url: https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/<revision>/Qwen3.8-27B-UD-Q4_K_M.gguf
    size: 16464440224           # bytes
    sha256: 322e194f...         # checked after the download
    path: qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_M.gguf   # under NS_MODELS
  mtp: q27-mtp                  # defined in qwen3.8-27b-q8.yml
optional_files: {}              # by role: files only some requests need (below)
guide: guides/chat.md           # how to prompt it (Markdown, relative to this folder)
```

`silo` also takes a name alone (`silo: qwen35`) or `none` (the shared kernels only); without it a model runs on its
architecture's silo when one is built. `nextcuda models search` shows each model's (`-`: the shared kernels). The
registry entry carries it as the loader's settings (`NS_SILO_NAME`, `NS_SILO_REQUIRED`, `NS_SILO=0`,
`NS_SILO_VARIANT`). A silo's variants are its ops tuned for other cards (CONTRIBUTING rule 5): a card pins one only to
measure it; left alone, each GPU takes the variant made for it. A variant may also carry engine options for its cards
(`settings:` in its `variant.yml`); a card's own `env` setting the same variable wins over the variant's, as `--opt`
and the environment do - set one in a card only when that model needs it on every card.

Files a request may choose among, too many to download with the model, go under `optional_files` (role -> a file or
another card's key, as `files`): `pull` registers the ones already in place and skips the rest unless given
`--optional`; `refresh` adds the ones in place at their path under a models folder (NS_MODELS, NS_MODEL_DIRS) and
drops the ones whose file is gone; they do not count in the model's download size. Pixal3D's options are so
(`model3d/pixal3d.yml`). A file with `made:` (the command that makes it on the box) in place of `url` is never
downloaded: `pull --optional` prints the command and goes on, and the file is registered once it is there.

Other keys: `local` (role: what it is - a part made on the machine rather than downloaded, found in nextsycl.conf
or another registry entry), `base` (a lora: the model it rides on), `defaults` (image / video / audio: the
request's defaults - steps, cfg, size, seconds ...), `speech` (audio: `voices`, `design`, `clone`).

### Image controls

A picture-making image card carries `controls:` - its request rules (steps, guidance, negative prompt, sizes, edits,
alpha, LoRAs, samplers, its own options), schema 1, read off the engine. The entry and the `system.models` row carry
them; the creative platform's image control and request builder enforce them. The schema and every model's values:
[docs/models.md](../docs/models.md) "Image controls".

### Inline annotations

`annotations.yml` says, per architecture, what a speech or song model's text may carry inline: the syntax, what it
does, how it was checked (each claim tested on the box; anything not measured says so) and a `keep` pattern. It is the
one source: every card of the architecture gets it (`annotations`, `annotations_note`), the speech text pass keeps the
spans the patterns match (where it would otherwise make brackets into pauses), the served guide ends with it as a
table, and `system.models` rows carry it for the platform's legend. A card's own `annotations` win.

### Concurrency and coexistence

Every card may carry what was measured about running it next to itself and next to others (`nextcuda models bench`
proposes the block; nothing edits a card without `--write`). A card with neither block is **unmeasured**: one copy a
card, shared with anything that fits - nothing changes for it until it is measured, and the pages and the API show
"unmeasured". Bad values are refused when the cards load, with the card's file name.

```yaml
concurrency:
  max_copies_per_card: 2          # never more copies of the model on one card than this (>= 1, default 1)
  recommended_copies: 1           # the n worth running (1..max, default 1): a further copy starts only when requests wait
  scaling: {"1": 1.0, "2": 1.18}  # measured total throughput of n copies relative to one (omit: unmeasured)
  measured: {date: 2026-10-31, card: RTX 5070, method: nextcuda models bench, notes: ""}   # who measured what, where
coexistence:
  mode: shared                    # shared (default) | exclusive: it gets its card to itself
  shared_with: ["kind:audio", "model:whisper-large-v3-turbo"]   # what may be a resident beside it (empty: anything that fits)
  exclusive_reason: ""            # required for exclusive: what fails or collapses when it shares
  peak_extra_gib: 1.5             # optional: working memory beyond vram_gib at its peak
```

`recommended_copies` is the n where adding a copy still pays at least 25% more total throughput; `exclusive` is what a
co-run that fails, or leaves either model under 50% of its own throughput, shows.

### Licences

Every card has `license` and `commercial` (and `license_note` where the licence puts conditions on commercial use):
the licence of the weights its files download - for a quantization the base model's too, and the stricter applies.
`commercial: false` means the licence forbids commercial use (CC BY-NC, research-only, a custom "non-commercial"
licence); a licence that allows it with conditions (a territory, a user or revenue limit, a notice to show, a
copyleft) is `commercial: true` and the conditions go in `license_note`. The pull copies the three keys into the
registry entry; an entry registered before (its `catalog` names a card) gets them from its card when the registry is
read - the registry's file is not rewritten. `system.models` / `system.state` rows, `/internal_api/info` of the model servers,
the video studio's denoiser list and `nextcuda models search` carry them, and every page shows a "non-commercial" tag
(the licence and its note as its tooltip) beside a model whose `commercial` is false. The licences as read from each
repository's `cardData.license` and its licence text (2026-10-27):

| cards | licence (`license`) | commercial | source |
| --- | --- | --- | --- |
| acestep-1.5, acestep-1.5-base | mit | yes | https://huggingface.co/ACE-Step/Ace-Step1.5 (Qwen3-Embedding inside: Apache-2.0) |
| breeze-tts-2, breeze-tts-2-q4 | breezeblue-research-and-non-commercial-1.1 | **no** | https://huggingface.co/BreezeBlue/Breeze-TTS-2/blob/main/LICENSE ("does not grant any commercial rights"; the GGUF repo https://huggingface.co/cstr/breeze-tts-2-GGUF follows it) |
| ergo-iq2xxs | amazon-ergo-open-weights-license | yes, with a note | https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md (a Model as a Service business above US$20 million yearly revenue needs an agreement with Amazon; acceptable use policy; the GGUFs https://huggingface.co/HumanjavaEnterprises/Ergo-upstream-GGUF and the drafter https://huggingface.co/Firworks/Ergo-dspark-GGUF carry the same text) |
| muse-glimmer-1.5-30b-iq3xxs-16g | apache-2.0 | yes | https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B (Apache-2.0); unsloth's GGUFs https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF (the model and its DFlash2 drafter) under the same terms (2026-12-24) |
| muse-glimmer-1.5-30b-gsq-iq2s-5070, -gsq-iq3xxs-5070 | apache-2.0 | yes | the same model; ISTA-DASLab's GGUFs https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF: Apache-2.0 (2026-12-30) |
| minimax-music3, minimax-music3-int8 | minimax-music3-community | yes, with a note | https://huggingface.co/MiniMaxAI/MiniMax-Music3/blob/main/LICENSE (show the name on a commercial product's interface; written authorization above US$20 million yearly revenue) |
| qwen3-tts-base, -custom, -design | apache-2.0 | yes | https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base (and -CustomVoice, -VoiceDesign) |
| vibevoice-1.5b, vibevoice-1.5b-int8 | mit | yes | https://huggingface.co/microsoft/VibeVoice-1.5B, https://huggingface.co/gguf-org/vibevoice-gguf (tokenizer: Qwen2.5-1.5B, Apache-2.0) |
| voxcpm2, voxcpm2-int8 | apache-2.0 | yes | https://huggingface.co/openbmb/VoxCPM2 |
| whisper-large-v3-turbo | mit | yes | https://huggingface.co/openai/whisper-large-v3-turbo |
| zonos3-mini | apache-2.0 | yes | https://huggingface.co/Zyphra/ZONOS3-Mini (the weights; the reference runtime github.com/Zyphra/ZONOS3-Mini: MIT) |
| depth-anything-v2-small | apache-2.0 | yes | https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf (Base and Large: CC-BY-NC-4.0, not offered) |
| ming-image-0.1-design | mit | yes | https://huggingface.co/inclusionAI/Ming-Image-0.1-Design, https://huggingface.co/Comfy-Org/Ming-Image |
| z-image-turbo | apache-2.0 | yes | https://huggingface.co/Tongyi-MAI/Z-Image-Turbo (the GGUF https://huggingface.co/unsloth/Z-Image-Turbo-GGUF and Qwen3-4B https://huggingface.co/Qwen/Qwen3-4B-GGUF: Apache-2.0) |
| moss-image-sft-q8, -turbo4-q8, -turbo8-q8, -dmd2-q8 | apache-2.0 | yes | https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT (the text encoder: Qwen3.5-9B, Apache-2.0) |
| olmocr-2-7b-q8 | apache-2.0 | yes | https://huggingface.co/allenai/olmOCR-2-7B-1025 |
| paddleocr-vl-1.6 | apache-2.0 | yes | https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6 |
| qwen-image-2.1-q8, -q6k, -rrq4 | qwen-research | **no** | https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE (grant "FOR NON-COMMERCIAL PURPOSES ONLY"; the GGUFs https://huggingface.co/leejet/Qwen-Image-2.1-GGUF say the licence follows the original) |
| qwen-image-2512-q4km | apache-2.0 | yes | https://huggingface.co/Qwen/Qwen-Image-2512 (Lightning LoRA and Qwen2.5-VL: Apache-2.0) |
| real-esrgan | bsd-3-clause | yes | https://github.com/xinntao/Real-ESRGAN |
| waifu2x | mit | yes | https://github.com/nagadomi/waifu2x |
| starvector-1b-im2svg | apache-2.0 | yes | https://huggingface.co/starvector/starvector-1b-im2svg |
| unlimited-ocr-q8, -q4 | mit | yes | https://huggingface.co/baidu/Unlimited-OCR |
| nemotron-3.5-super-iq1m | openmdw-1.1 | yes | https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16 (OpenMDW 1.1, permissive) |
| qwen3.8-27b-gsq-iq3s, -iq3s-long | apache-2.0 | yes | https://huggingface.co/Qwen/Qwen3.8-27B |
| animateanymesh | apache-2.0 | yes, with a note | https://huggingface.co/JarrentWu/AnimateAnyMesh (tokenizer files from Stable Diffusion 1.5: CreativeML OpenRAIL-M) |
| hunyuan3d-2.1, hunyuan3d-2.1-paint | tencent-hunyuan-community | yes, with a note | https://huggingface.co/tencent/Hunyuan3D-2.1/blob/main/LICENSE (not licensed in the EU, UK, South Korea; above 1 million monthly active users ask Tencent) |
| hunyuan3d-2mini-turbo | tencent-hunyuan-community | yes, with a note | https://huggingface.co/tencent/Hunyuan3D-2mini/blob/main/LICENSE (the same terms, for 2.0) |
| pixal3d | mit | yes, with a note | https://huggingface.co/TencentARC/Pixal3D (MIT); DINOv3 features under Meta's DINOv3 licence |
| trellis2, trellis2-512 | mit | yes, with a note | https://huggingface.co/microsoft/TRELLIS.2-4B (MIT); DINOv3 as above; BiRefNet (MIT) |
| rignet | gpl-3.0 | yes, with a note | https://github.com/zhan-xu/RigNet (GPLv3; UMass offers a commercial licence) |
| unirig | mit | yes | https://huggingface.co/VAST-AI/UniRig |
| skintokens | mit | yes | https://huggingface.co/VAST-AI/SkinTokens (code https://github.com/VAST-AI-Research/SkinTokens: MIT) |
| unimate | cc-by-nc-4.0 | **no** | https://huggingface.co/Linzhan/UniMate (the checkpoints CC BY-NC 4.0; the code https://github.com/Friedrich-M/UniMate MIT; flan-T5-base Apache-2.0) |
| rmbg-3.0 | cc-by-nc-4.0 | **no** | https://huggingface.co/briaai/RMBG-3.0 (the weights CC BY-NC 4.0; its encoder Qwen3-VL-4B and FLUX.2's VAE Apache-2.0) |
| cosmos3-edge, cosmos3-edge-image | openmdw-1.1 | yes | https://huggingface.co/nvidia/Cosmos3-Edge (OpenMDW 1.1, permissive; Wan 2.2's VAE inside) |
| minimax-h3, -q4km, -q6k, -q8, -ref2va | minimax-h3-community | yes, with a note | https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE (not licensed in the EU, UK, South Korea or the US; US$20 million yearly revenue needs written authorization; show "MiniMax H3"; outputs may not train another model; encoder Qwen3-VL-32B, Apache-2.0) |

The rules, checked when the cards load and by `cargo test` (`the_model_cards_are_whole`): the id is the file's
name and the kind its folder; a file key is defined once (defining it again the same way is allowed) and every key
a card names is defined; links are https and pinned, with a size and a SHA-256; a model's guide exists; every
`{role}` in `env` is one of its files or local parts; it has a `license` and `commercial: true` or `false` (and a
`license_note`, when present, that is a sentence). An entry registered without a card (`models add`) gets the
guide of a card of its architecture, else of its kind.

## Trained resolution

What an image, video or 3D model was trained at or is best at, when its own docs, config or port notes say so - so a
page that picks a size can show it and warn before someone picks something smaller. The front door copies the block
into the model's row of `system.models` and `system.state` (its registry entry's, else its card's; null when neither
states one) and answers it to a model's page at `/open/<id>/internal_api/trained`; the home page shows it under the
model's name, and the image page's size row warns (never refuses) when the chosen
width x height is below it. Checked at load (`glue/models` catalog `trained_check`). Never invented: a card whose
model states nothing leaves it out.

```yaml
trained_resolution:
  sizes: ['2048x2048']           # WxH it was trained at or tuned for (aspect buckets: each one)
  pixels: [1048576, 2097152]     # and / or areas (width x height) it was trained around
  min_pixels: 4194304            # optional: below this area it is worse - the warning's floor (else its smallest size or area)
  note: 'Distilled for 2048 x 2048; below 4 MP it leaves a grid (docs/ports/...).'   # where it comes from, what is worse
```

## Family, release day and tags

The front door's page lists each kind's models in an order a person picks (as listed, by family, by release day, by
measured speed) and filters every list by functionality tags; `system.models` rows carry the three (the entry's, else
the card's: `family`, `released`, `tags`).

- `family` (every card): the model's family as people call it - DeepSeek, Qwen, GLM, MiniMax (its chat and music
  models), H3 (MiniMax H3 and what is built on it: H3-Image, P-H3-Image, pi-H3, its LoRAs), Hunyuan, Nemotron, Ming ...
  A fine-tune keeps its base's family when its name does (Swift-1.5-Qwen3.8-Flash-Next: Qwen), else its own (Libra,
  Breeze). Variants of one model (quantizations, -fast, -256k, a card per GPU) say the same.
- `released`: the day the **original** model was published, YYYY-MM-DD - the `createdAt` of its Hugging Face repository
  (`https://huggingface.co/api/models/<repo>`), not the quantized repository the files come from: follow the file's
  repository's `cardData.base_model` back through quantizations to the weights the card's model is. Its own weights
  are its own model (a fine-tune, an uncensored edit, a distillation, an expert-pruned release such as REAP or ISTA's
  Coder, a looped adapter: that repository's day); a drafter, an engine setting or a context size is not (the base's
  day). Variants of one model say the same day. The comment beside it names the repository. **Never guessed**: a model
  with no Hugging Face repository of its own (files from GitHub releases, Civitai, a Drive link; a repository that is
  private) leaves it out, and the page shows no day. Checked at load (`catalog::meta_check`: a real day) and by
  `cargo test` (`every_model_card_has_a_family_and_a_real_release_day`).
- `tags`: functionality the page cannot derive from the card's other fields - `code` (made for code), `uncensored`
  (refusals removed). The rest the front door derives (glue/serve/src/home/tags.rs): `tools`, `tasks`, the context's
  size class (`1M ctx` ... `short ctx`), `vision`, `draft` (a drafter or MTP block), `looped`; an image model's
  `generate`, `edit`, `few-step`, `describe`, `ocr`, `upscale`, `svg`, `cutout`, `depth`, `transparent`; a speech or
  sound model's `speech`, `clone`, `design`, `voices`, `direction`, `events`, `multi-speaker`, `realtime`,
  `transcribe`, `isolate`, `music`; a 3D model's `mesh`, `splats`, `texture`, `paint`, `rig`, `animate`, `refine`; a
  video model's `few-step`, `2k regen`; and for all `silo`, `streams`, `multi-gpu` (one copy over several cards),
  `commercial` / `non-commercial`.

## Summary

`summary` is two plain sentences for someone choosing a model; the front door's page shows them folded under the
model's name (its registered rows and the ones not downloaded), and its model rows carry them (`summary`: the entry's,
else the card's, read live). The first says what the card is against its base model - `Qwen3.8-27B at IQ3_S with
Tencent's DSpine draft`, `the int8 version of VoxCPM2`; a model with no other card says what it is and does. The second
says what that buys or costs against the base or its siblings, with the card's own numbers where there are some (on
this box's cards: the RTX 5070 and RTX 3060): speed (pp / tg for a language model), memory or size, what quality it gives
up, what it gains or loses, a licence limit that matters (non-commercial). No internal paths and no parity figures;
nothing the card does not say. `cargo test` (`every_model_card_has_a_two_sentence_summary`) holds every card to exactly
two sentences.
