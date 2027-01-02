# Environment variables

Every environment variable nextsycl reads - the program, the servers, the engines, the kernels, the build. One row
each: its default (what happens when it is unset), what it does, what reads it (`cli`, `serve`, `switch`, `studio`,
an engine as `llm <arch>` / `image <arch>` / `audio <arch>` / `video <arch>`, `kernels:<lib>`, `build`).
`cli/nextsycl/tests/architecture.rs` checks that every name the code reads is here.

- **nextsycl.conf or the environment.** The program's settings (`cfg.get`) are read from the environment, then
  `nextsycl.conf` beside the repository (`dist/../nextsycl.conf`, the file `nextsycl serve`'s Config tab edits),
  then `~/.config/nextsycl.conf`: the first that has the name wins - the environment over the files. An empty value
  counts as unset. The engine and kernel variables are read with getenv where they run (in the container): set them
  in the file - the program forwards `NS_QW_*`, `NS_DS2_*`, `NS_QI_*`, `NS_MM3_*`, `NS_Q3T_*`, `NS_VCP_*`, `NSD_*` and `H3_*` to
  the engine's container - or with `--opt-NAME`.
- **`--opt-NAME VALUE`** sets an engine's declared variable for one command (README "Engine options"; `nextsycl
  <kind> engines` lists them). Rows with `(--opt-NAME)` are those.
- **Debug:** and **Experiment:** mark switches for measuring and A/B runs, not for serving.

## nextcuda's own (phase 1)

What the image engines read. (Everything below that mentions SYCL, Arc or the kernel libraries is
nextsycl's, kept until phase 2 replaces it.)

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NC_Q2512_RESERVE_GIB` | 3.5 | card memory Qwen-Image 2512 keeps for its activations and VAE when its transformer's blocks are placed; the blocks past it stream from pinned host memory each step (`--opt-reserve`) | image qwenimage21 |
| `NC_QIL_RESERVE_GIB` | 4.5 | card memory Qwen-Image-Layered keeps for a request's activations and the VAE when its transformer's blocks are placed (640 px with up to 8 layers); the blocks past it stream from pinned host memory each step (`--opt-reserve`) | image qwenimage21 |
| `NC_FLASHVSR_SPLIT` | 17,13 on two cards, 30 on one | the FlashVSR DiT's 30 blocks over the model's cards, in order (`--opt-split`); the first card also holds the LQ projection | image flashvsr |
| `NC_PROPAINTER_ARENA` | 1 | ProPainter's arena on its card, in GiB (`--opt-arena_gib`): the small temporaries and the convolutions' columns; the large activations are allocations of their own | image propainter |
| `NC_PROPAINTER_PRECISION` | half | ProPainter's matrix products: `half` (IEEE half inputs and weights accumulated in float32 on the tensor cores, as the script's --fp16) or `float` (float32 throughout: the script's default, what `image check` compares by default) | image propainter |
| `NC_PROPAINTER_PROFILE` | 0 | 1: ProPainter logs where a clip's time went at its end (seconds a frame in RAFT, the flow completion, the propagation and the windows) | image propainter |
| `NC_FLASHVSR_DECODER` | first | the card FlashVSR's decoder runs on: first or last of the model's cards (`--opt-decoder`) | image flashvsr |
| `NC_FLASHVSR_PROFILE` | 0 | 1: FlashVSR waits for its cards at each stage and logs where a clip's time went | image flashvsr |
| `NC_FLASHVSR_PIPELINE` | 1 | 0: FlashVSR's cards take turns instead of overlapping (the second card's blocks for a chunk beside the first card's decoding of the one before) | image flashvsr |
| `NC_FLASHVSR_CONV` | implicit | im2col: FlashVSR's decoder convolutions unfolded and multiplied by cuBLAS (the first path) instead of its implicit-GEMM kernel | image flashvsr |
| `NS_BLOB_OUT` | ~/.local/share/nextcuda/blobs | where the front door keeps what POST /rpc/blob.upload received, by id (an XXH3-128 hash of the bytes); a made file is registered where it is, nothing copied (docs/api/blob.md) | serve |
| `NS_SVG_DUMP` | 0 | 1: `nextcuda image svg-check` writes its own pixels and point gradients beside the reference's (nextcuda_pre.npy, nextcuda_g_points.npy) | image svgrender |
| `NC_FLASHVSR_TILE` | auto | 1: FlashVSR runs a clip in tiles over segments even when it fits the cards whole; 0: never (a size too big is refused); auto: in tiles when the cards cannot hold it whole (x4 of 864 x 480) | image flashvsr |
| `NEXTCUDA_URL` | http://127.0.0.1:8000 | the front door tooling/test_vsr_frontdoor.sh sends its clips to | tooling |
| `NEXTCUDA_BIN` | ../dist/nextcuda beside the script | the program tooling/test_upscale_names.sh starts its two servers with | tooling |
| `NEXTCUDA_TOKEN` | serve.json's token | the token tooling/test_vsr_frontdoor.sh sends | tooling |

`NC_*` (the prefix) is read from `nextcuda.conf` and the environment into every image engine's load settings.

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `CUDA_DEVICE_ORDER` | PCI_BUS_ID (set by the program when unset) | how CUDA numbers the GPUs: nvidia-smi's order, not fastest first | runtime (every kind) |
| `CUDA_MODULE_LOADING` | for `nextcuda llm ... FILE`, by the file's engine (set by the program when unset): LAZY for nemotronh, qwen35, qwen35loop and inkling2, EAGER for the others; CUDA's LAZY otherwise | EAGER: kernels loaded with their libraries, so the first prompt after a load does not pay each kernel's load (5070: Qwen4-35B-A3B NVFP4, 1,133 tokens 1,575 -> 2,060 tok/s; Janus-Pro-7B, 1,155 tokens 1,700 -> 2,865). LAZY: each kernel at its first launch. The four named run prompt products on cuBLAS, which is opened inside the first prompt: eagerly, all of its kernels came with it (1.2-1.8 s more on that prompt, and VRAM: Looped Qwen3.8 over a 3060 and a 5070 had no room for its session) | runtime (llm) |
| `NEXTCUDA_LIB` | the copy inside the binary, else the library beside the executable | the kind's kernel library to load (a `libnextcuda-<kind>.so` path; set, the copy inside the binary is not used) | runtime (every kind) |
| `NS_LIB_FROM_DISK` | unset: the kernel libraries are read from inside the binary (when it was built with them: `tooling/deploy.sh` with `EMBED=1`) | `1`: open `libnextcuda-<kind>.so` from the files beside the executable instead (rebuild a kernel without relinking the program) | runtime (every kind), cli |
| `NS_VOICE_TRANSCRIBE` | 1 | the front door hears each saved voice that has no text or no word times (never heard) once with the enabled recogniser (Whisper large-v3-turbo: an `audio.transcribe` job labelled "voice transcript: NAME", priority -5, one at a time; a minute after the start, then every 10 min, and at once after `audio.voices.add` without text) and keeps the transcript with it: `text` filled when it had none (a text given stays), `words` (their times), `transcribed` {model, at, text}; 0: the voices are left as they are | serve |
| `NS_WFE_FROM_DISK` | unset: the front ends are read from inside the binary | `1`: read the pages and modules from `dist/wfe` instead of the embedded copy (edit a page and reload, no rebuild) | serve, studio, image/audio/model3d servers, cli |

### Build

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `TOOLCHAIN_IMAGE` | localhost/nextcuda-toolchain:<Containerfile hash> | the debian:trixie image the Rust program is built and tested in (made from `tooling/Containerfile` when missing: a changed Containerfile makes a new one; it has ffmpeg and procps for the tests) | build |
| `CONTAINER_TOOL` | podman, else docker | the container program for that build | build |
| `CUDA_HOME` | /usr/local/cuda | the CUDA toolkit | build (kernels) |
| `NVCC` | $CUDA_HOME/bin/nvcc | the CUDA compiler | build (kernels) |
| `ARCHS` | 86 120 | the GPU architectures kernels are built for (the 3060, the 5070; PTX of the newest) | build (kernels) |
| `OUT` | ../dist | where the libraries go | build (kernels) |
| `OBJ` | ../target/kernels | the object files | build (kernels) |
| `KINDS` | llm image video audio model3d | only these kinds' kernel libraries (a single-model build: its kind's) | build (kernels) |
| `SILOS` | all | only these architectures' silos, e.g. `qwen4` | build (kernels) |
| `NS_WINDOWS` | from uname (MINGW/MSYS: 1) | `1`: the Windows build of the kernels - `nextcuda-<kind>.dll` and its import library, the silos linked against it, the shared C runtime, the exports listed by dumpbin | build (kernels) |
| `NS_LIB_KINDS` | every kind | the kinds whose kernel libraries the binary embeds (`crates/sys/build.rs`) | build |
| `NS_LIB_SILOS` | none | silos the binary embeds too (`silo/libnextcuda-<arch>.so`; a single-model program's) | build |
| `CARGO_CFG_WINDOWS` | set by cargo for a Windows target | the embedded libraries' names: `nextcuda-<kind>.dll` | build |
| `NS_SOLO_CARD` | llm/qwen4-35b-a3b-nvfp4 | the model card (under model-cards/, no .yml) a single-model program serves (`cli/solo`, `tooling/solo.sh`) | build (cli/solo) |
| `SOLO_ARCHS` | 80 86 89 90 120 | the GPU architectures the single-model programs' kernels are built for (`tooling/solo.sh`) | build (solo) |
| `CARGO_TARGET_DIR` | target-solo | where `tooling/solo.sh` has cargo build | build (solo) |
| `LOCALAPPDATA` | set by Windows | where a Windows program writes the kernel libraries it carries (`nextcuda\lib\<hash>`), to open them | runtime (Windows) |
| `APPDATA` | set by Windows | where a single-model program saves its settings on Windows (`nextcuda\<card id>.json`; `$XDG_CONFIG_HOME/nextcuda` elsewhere) | solo |
| `NEXTCUDA_HOST` | none | the GPU host `tooling/deploy.sh` puts it on, when not given as its argument | deploy |
| `SKIP_BUILD` | unset | 1: deploy `dist/` as it is | deploy |
| `SKIP_KERNELS` | unset | 1: do not rebuild the CUDA libraries on the host | deploy |
| `RESTART` | 1 | 0: copy the files, leave the service as it was | deploy |
| `EMBED` | unset: the binary carries no kernel libraries (the host's files are opened) | 1: build the kernels on the host first, bring the libraries back to `target-trixie/embed-libs` and embed them in the binary | deploy |
| `NS_LIB_DIST` | `dist/` beside the repository (where the GPU host's build puts them; empty on a build machine) | build time: the directory `crates/sys/build.rs` embeds the kernel libraries from (`build.sh` passes it into its container: a path under the repository, as `/build/...`) | build |
| `NS_WFE_DIST` | `dist/wfe` beside the repository | build time: the directory `glue/serve/build.rs` embeds into the binary (`build.sh` builds it first) | build |
| `CARGO_MANIFEST_DIR`, `OUT_DIR` | set by cargo | where `glue/serve/build.rs` and `crates/sys/build.rs` find the repository and write the lists of embedded files | build |

## Runtime and paths

Where the program, its libraries, its models and its sockets are.

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NEXTSYCL_LIB` | the library beside the executable, else dist/ of the working directory | the kind's kernel library to load (a `libnextsycl-<kind>.so` path) | runtime (every kind) |
| `NS_CONTAINER_ENGINE` | podman, else docker (whichever is on PATH) | the container program | cli (llm, image, audio, video start) |
| `NS_DIST` | the program's own directory | dist/: where the program, the kernel libraries and wfe/ are looked for; nextsycl.conf is read from its parent | cli, serve |
| `NS_IMAGE` | localhost/nextsycl-build (`./build.sh image`) | the container image with the oneAPI runtime the servers run in; build.sh builds in it too | cli (llm, image, audio, video start), build (build.sh) |
| `NS_IN_IMAGE` | unset | set inside the image when the program re-runs a GPU command there (a host without oneAPI: `gpus`, `llm generate`, the selftests ...); set, the command runs in this process | cli |
| `NS_MODELS` | none (llm start fails: set it) | host directory with the model files, mounted as /models in the containers; `models pull` puts files there | cli (llm, image, audio, video start; models pull) |
| `NS_MOUNTS` | none | more read-only mounts for the chat server's container, `host:inside[,...]` (another model folder, a draft layer, a profile) | cli (llm start) |
| `NS_SILO` | silos on | 0: no model silo, every model on the shared kernels (the A/B for a silo) | runtime (every kind) |
| `NS_SILO_NAME` | the architecture's own | another silo of the engine's ABI to load (dist/silo/libnextcuda-<name>.so) - a model card's `silo.name` | runtime (every kind) |
| `NS_SILO_REQUIRED` | 0 | 1: refuse to load when the silo is not built (no fall back to the shared kernels) - a model card's `silo.required` | runtime (every kind) |
| `NS_SILO_DIR` | silo/ beside the kind's kernel library (beside the executable for one inside the binary) | directory holding the silos (`libnextcuda-<arch>.so`) and their variants (`libnextcuda-<arch>@<name>.so` with `.yml` beside) | runtime (every kind) |
| `NS_SILO_VARIANT` | by the card | a silo variant (`kernels/<kind>/<arch>/silo/variants/<name>`, built as dist/silo/libnextcuda-<arch>@<name>.so with its manifest beside it) on every GPU, or `none`: the default silo's ops alone. Unset: each GPU takes the variant its manifest's `match` rule fits (an engine that binds per GPU), or the one every GPU of the process fits - a model card's `silo.variant`. The variant chosen also brings its manifest's `settings` (engine options) as the engine's defaults, below a model card's settings, `--opt` and the environment | runtime (every kind) |
| `NS_SOCKET_DIR` | $XDG_RUNTIME_DIR/nextsycl (serve's pid and marker files: /tmp) | where the control sockets live (mounted into the containers) | cli, serve, llm, video, studio |

## Front door and services

`nextsycl serve` (:8000), `nextsycl switch` and the servers' web access (README "Host services").

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NS_API_TOKEN` | made once, kept in serve.json beside the registry | the front door API's bearer token; `audio voices design` uses it to call the front door | serve, cli (audio) |
| `NS_MODEL3D_PORT` | 8088 | the 3D server's port, as the front door reaches it | serve |
| `NS_MODEL3D_PORT2` | 8098 | the second 3D server's port (`model3d start --slot 1`), as `NS_AUDIO_PORT2` | serve |
| `NS_MODEL_DIRS` | none | more models folders, one a drive, comma-separated: a model moved to that drive (`system.move`, `nextcuda models move`) goes there, else to `<mount>/nextcuda-models`; NS_MODELS is the first models folder | serve (drives), cli (drives, models move) |
| `NEXTCUDA_HOME` | ~/nextcuda | where tooling/open-webui.sh finds serve.json (the front door's token) | tooling (open-webui.sh) |
| `OWUI_PORT` | 3000 | the port tooling/open-webui.sh publishes Open WebUI on | tooling (open-webui.sh) |
| `OWUI_IMAGE` | ghcr.io/open-webui/open-webui:main | the Open WebUI image tooling/open-webui.sh runs | tooling (open-webui.sh) |
| `NS_ARCHIVE` | archive.json beside `NS_REGISTRY` | the archived models' record: files moved off this box (`nextcuda models archive`; docs/models.md, Archived models) - an archived card shows as such on the page and in `models search` | cli (models), serve |
| `NS_AUDIO_PORT` | 8087 | the audio server's port, as the front door reaches it | serve |
| `NS_AUDIO_PORT2` | 8097 | the second audio server's port (`audio start --slot 1`): a model enabled on two cards runs on both while its work keeps the first busy; 0: one server | serve |
| `NS_SPEECH_NORMALIZE` | 1 | 0: speech's text as sent (by default math and code symbols are said as words - âˆš "square root of", = "equals", d_k "d sub k" - and markdown's marks dropped; a request's `normalize: false` too) | serve (audio) |
| `NS_VCP_CONTINUE` | 0 | 1: VoxCPM2 continues a saved voice's recording (its transcript the prompt's) instead of taking its timbre alone - continuing led the recording's last words into each sentence | audio voxcpm2 |
| `NS_CHAT_UI_PORT` | 3000 | Open WebUI's port (the page's link; tooling/open-webui.sh's OWUI_PORT) | serve |
| `NS_CORS` | loopback origins only | more web origins that may call the servers from a browser, comma-separated (`*`: any) | cli (llm, image, audio start) |
| `NS_BENCH_LOCKED` | unset | set to 1 by `nextcuda models bench` itself once it runs under `flock ~/.nextcuda-gpu.lock` (every GPU run takes that lock); not for setting by hand | cli |
| `NS_MAX_RSVP_S` | 86400 | the longest keep-alive a request's `rsvp_s` is granted (seconds; larger is clamped, 0 or unset: a day); a model held by an `rsvp_s` is not unloaded when idle nor stopped for another model's room until the hold ends | serve |
| `NS_AUTO_PULL` | 0 | 1: a request naming a model a card offers that is not downloaded starts its download (`system.models.pull`) and waits for it, a job saying `downloading <model>: N%`; 0: it is refused 409 `model_not_downloaded` (error.model, bytes, fits, pull). Read on every request, so the page's checkbox needs no restart | serve |
| `NS_IDLE_MINUTES` | 10 | an enabled model unloads after this long without a request (0: never); the switcher uses the same unless --idle-minutes | serve, switch |
| `NS_IMAGE_PORT` | 8086 | the image server's port, as the front door reaches it | serve |
| `NS_IMAGE_PORT2` | 8096 | the second image server's port (`image start --slot 1`), as `NS_AUDIO_PORT2` | serve |
| `NS_PORT` | 8085 | the chat server's port (also the url the registry gives chat entries) | cli (llm start), serve, switch |
| `NS_SERVE_PORT` | 8000 | the front door's port; `audio voices design` calls it there | serve, cli (audio) |
| `NS_TLS_PORT` | 8443 | the front door's https port: the same routes as `NS_SERVE_PORT` over TLS (rustls, the pure-Rust graviola provider), with a self-signed certificate; browsers give a page the microphone only over https. 0: none. `GET /cert.pem` hands the certificate out, to trust once on a device. The http port is unchanged (no redirect) | serve |
| `NS_TLS_CERT` | tls/cert.pem beside serve.json | the https certificate (PEM): made on the first start (10 years, ECDSA P-256) and kept, so a browser's exception stays good; a new one only when it is missing, within 30 days of its end, or lacks a name of `NS_TLS_SANS`. A certificate made elsewhere is used as it is, never replaced | serve |
| `NS_TLS_KEY` | tls/key.pem beside serve.json | its private key (PEM, mode 600) | serve |
| `NS_TLS_SANS` | the names found | the names and addresses a new certificate is for, comma-separated; unset: localhost, 127.0.0.1, ::1, the hostname, the tailnet name and addresses, every stable address of the host (read when it is made) | serve |
| `OWUI_TOKEN` | a sign-in (works as is with WEBUI_AUTH=False) | Open WebUI's admin token for `glue/openwebui/install.sh` (it installs the pp / tg speed filter) | glue (openwebui install) |
| `NS_SWITCH_PORT` | 8001 | the model switcher's port, as the front door reaches it (the switcher itself listens on --port, 8001) | serve |

## Model registry and catalog

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NS_MODEL_CARDS` | dist/model-cards, else dist/../model-cards | the model cards' directory (`<kind>/<id>.yml`): what `models search` and `pull` offer, the prompt guides | cli (models search, pull), serve |
| `NS_REGISTRY` | ~/.config/nextsycl/models.json | the model registry (`nextsycl models`) | cli, serve, switch, studio, llm, image, audio, video |
| `NS_STUDIO_MODES` | none (no sync) | the H3 studio's llm-modes file: each registry change rewrites its nextsycl modes (one a model) | cli (models), serve |

## llm engines

### The chat server: `nextsycl llm start`

Settings the program turns into the chat server's flags and container; a registry entry's own values win.

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NS_CACHE_DIR` | ~/.cache/nextsycl/prompts | where prompt-cache checkpoints go when pushed out of host memory (mounted as /cache) | cli (llm start) |
| `NS_CACHE_DISK_GIB` | 32 | the prompt cache's disk budget (0: no disk tier) | cli (llm start) |
| `NS_CACHE_TTL_HOURS` | 24 | how long disk checkpoints are kept | cli (llm start) |
| `NS_CTX` | 65536 | tokens of context a session, or one a session: 262144,32768 (--ctx) | cli (llm start) |
| `NS_EFFORT` | low | default reasoning effort (--effort) | cli (llm start) |
| `NS_GPUS` | all | the chat server's GPUs when the command and the model do not say ("0 1" or "0,1") | cli (llm start) |
| `NS_HOST` | 127.0.0.1 | the chat server's address (0.0.0.0: the network) (--host) | cli (llm start) |
| `NS_KEEP_REQUESTS` | 100 | ended requests kept for ps and inspect (--keep-requests) | cli (llm start) |
| `NS_MAX_TOKENS` | to the context's end | tokens a request without max_tokens may make (--max-tokens) | cli (llm start) |
| `NS_THINK_LOGPROBS` | 0 | 1: a stream's thinking tokens carry their logprobs too (benches that hash every token id of a model that always thinks) | cli (llm serve) |
| `NS_MODEL` | /models/glm53-iq2/GLM-5.3-Flash-Uncensored-IQ2-imatrix-MTP-ds4.gguf | the model file when no registry entry names one (--model) | cli (llm start) |
| `NS_NAME` | glm-5.3-flash-uncensored | the model name the chat server answers as (--name) | cli (llm start) |
| `NS_NO_MTP` | off | 1: decode without the draft block (--no-mtp) | cli (llm start) |
| `NS_PARALLEL` | 2 | requests decoded together (--parallel) | cli (llm start) |
| `NS_PROMPT_CACHE_MIB` | 4096 | host memory for the prompt cache, MiB (0: off) (--prompt-cache-mib) | cli (llm start) |
| `NS_QW_*` | none | every NS_QW_ setting in nextsycl.conf or the environment is passed into the chat server's container (a registry entry's own value wins) | cli (llm start) |
| `NS_DS2_*` | none | every NS_DS2_ setting (the deepseek2 engine's) is passed into the chat server's container the same way | cli (llm start) |

### Every llm engine

The llm kind's common options (`nextsycl_llm::COMMON_OPTIONS`); what each engine makes of them differs, as noted.

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NS_GLM_WARM` | 2 | Experts the idle cores read into their caches for the next layer, on the same guess as NS_GLM_AHEAD (--opt-warm) | llm glm5next |
| `NS_KV` | q8 | The caches' form, shown among the server's settings; glm5next keeps q8 (544 bytes a token and layer) whatever it says | glue serve; cli (passes it to the container) |
| `NS_PREFILL_CHUNK` | the engine's | Tokens a prompt chunk, shown among the server's settings; glm5next takes NS_GLM_GROUP | glue serve; cli (passes it to the container) |
| `NS_PROFILE` | off | Time the passes by section (1: GPU synced at each boundary; gpu: device timestamps, no syncs; deepseek2: 1 its decode passes, prompt its prompt passes) (--opt-profile) | llm glm5next, llm qwen35 (NS_Q35_PROFILE needs gpu), llm deepseek2, kernels:ns (gpu: profiling queues) |
| `NS_SPLIT` | even by layer count (glm5next); planned by free VRAM (qwen4exp, qwen35, nemotron_h_moe) | Layers per GPU. glm5next, nemotron_h_moe: A,B,... layer counts of each GPU but the last; qwen4exp, qwen35: the first layer of each GPU after the first (same for two GPUs) (--opt-split) | llm glm5next, llm qwen4exp, llm qwen35, llm nemotronh |
| `NS_VRAM_GUARD_GIB` | glm5next: off; qwen4exp: 1.5 | VRAM (GiB) to keep free. glm5next: a prompt read stops with an error once a GPU has less free after a chunk; qwen4exp: the load plan's margin a GPU (--opt-vram-guard-gib) | llm glm5next, llm qwen4exp; cli (passes it to the container) |

### deepseek41

DeepSeek-V4.1-Flash (`llm/deepseek41`, `kernels/llm/deepseek41`; docs/ports/deepseek41.md). `nextcuda info` plans with these and a
load takes them.

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `C3_NGL` | 99 | c3-ref (reference/cascade3): llama.cpp's layers on the GPUs | reference/cascade3 |
| `C3_REF` | ~/cascade3-scratch/ref | Where c3-ref is built | reference/cascade3 |
| `C3_UBATCH` | 512 | c3-ref: llama.cpp's batch and ubatch (the rows a pass) | reference/cascade3 |
| `DS41_EMBD` | 5120 | ds41-vis-ref: the width of a picture row (the model's embedding width) it writes | reference/deepseek41 |
| `DS41_GEN_RE` | none | Ds41-ref: the same for the generated rows | reference/deepseek41 |
| `DS41_MAX_TOKENS` | 1024 | ds41-vis-ref: the most rows a picture takes (mtmd's image_max_tokens) | reference/deepseek41 |
| `DS41_LIST` | none | Ds41-ref: the texts, name<TAB>file<TAB>tokens to generate<TAB>logits | reference/deepseek41 |
| `DS41_OUT` | none | Ds41-ref: the directory it writes to | reference/deepseek41 |
| `DS41_RE` | none | Ds41-ref: a pattern of graph tensor names to write for the text's rows | reference/deepseek41 |
| `DS41_REF` | ~/models/nextcuda/dsv41-iq2/work/ref | Where ds41-ref is built (beside the llama.cpp image's libraries) | reference/deepseek41 |
| `DS41_STRINGS` | none | Ds41-ref: a JSON list of strings to tokenize | reference/deepseek41 |
| `NC_EMBD` | 3072 | nc-vis-ref: the width of a picture row (the model's embedding width) it writes | reference/nemochonk |
| `NC_GEN_RE` | none | nc-ref: a pattern of graph tensor names to write for the generated rows | reference/nemochonk |
| `NC_LIST` | none | nc-ref: the texts, name<TAB>file<TAB>tokens to generate<TAB>logits | reference/nemochonk |
| `NC_MAX_TOKENS` | mtmd's own | nc-vis-ref: the most rows a picture takes (mtmd's image_max_tokens) | reference/nemochonk |
| `NC_OUT` | none (nc-vis-ref: `.`) | nc-ref and nc-vis-ref: the directory they write to | reference/nemochonk |
| `NC_RE` | none | nc-ref: a pattern of graph tensor names to write for the text's rows | reference/nemochonk |
| `NC_REF` | ~/models/nextcuda/nemochonk-q3km/work/ref | Where nc-ref is built (beside the llama.cpp image's libraries) | reference/nemochonk |
| `NC_STRINGS` | none | nc-ref: a JSON list of strings to tokenize | reference/nemochonk |
| `MG_GEN_RE` | none | mg-ref: a pattern of graph tensor names to write for the generated rows | reference/museglimmer |
| `MG_LIST` | none | mg-ref: the texts, name<TAB>file<TAB>tokens to generate<TAB>logits | reference/museglimmer |
| `MG_OUT` | none | mg-ref: where each text's directory goes | reference/museglimmer |
| `MG_RE` | none | mg-ref: a pattern of graph tensor names to write for the text's rows (l_out-3: [rows][6656]) | reference/museglimmer |
| `MG_STRINGS` | none | mg-ref: a JSON list of strings whose ids go to MG_OUT/tokenizer.json | reference/museglimmer |
| `MG_REF` | ~/models/nextcuda/muse-glimmer/work/ref | Where mg-ref is built (beside the llama.cpp image's libraries) | reference/museglimmer |
| `NS_DS41_CHUNK` | 1024 | Rows a prompt pass takes at most (16 to 2048), and the plan sets work buffers aside for: a pass reads every expert a layer routes to once, so bigger passes read the experts not in VRAM fewer times, at the cost of VRAM expert slots (on a 16 GB card 512 rows leave 855 slots, 1024 rows 777: decode 9.85 against 9.78 tok/s over 1000 tokens, a 10K prompt 39.1 against 48.1 tok/s) (--opt-chunk) | llm deepseek41 |
| `NS_DS41_COMP1` | unset | `1`: a one-row pass's compressors (ratio past 1) make their kv and gate rows in place in the pending block (one launch for both on the silo) and pool the block from there at its last row, in place of the copies through a scratch block and the history copy (up to 2 x 128 rows a layer): the same values. A rollback of such a pass restores nothing for those layers (it never wrote the rows before its own) | llm deepseek41 |
| `NS_DS41_CPU_SILO` | unset | `1`: the host's expert products take the engine's tuned CPU kernels (`llm/deepseek41/src/cpu/silo.rs`: IQ1_M with the block delta folded into a 4096-entry codebook) where they have one, the plain ones (x86.rs, the reference) elsewhere; the same bits. `NS_SILO=0` keeps the plain ones | llm deepseek41 |
| `NS_DS41_CPU` | the vector products where the CPU has them | `plain`: the CPU expert products one value at a time (their reference) | llm deepseek41 |
| `NS_DS41_CPU_TILE` | 256 | Rows of a matrix a part of a one-row call's host work takes (a multiple of 16 dividing both widths, else 256): smaller parts balance 1-2-expert calls over the threads. The same products (`tile_rate` bench: 64 or 128 rows 1-3% faster on 1-expert calls, the same on 2) | llm deepseek41 |
| `NS_DS41_EARLY_WAKE` | unset | `1`: a one-row pass wakes the host workers as soon as its router readback is back (before the routing, placement, prefetch and the card's launches), and the host call skips its own wake when that one is recent (3/4 of `NS_DS41_POOL_SPIN`) | llm deepseek41 |
| `NS_DS41_ECHO` | 0 | 1: drafts taken from the conversation itself where its last tokens stood before (prompt lookup; glm5next's echo index), verified exactly as the drafter's are, so the text is the same and copies take fewer passes. Without the DSpark drafter (the installed setting) they are the only drafts (--opt-echo) | llm deepseek41 |
| `NS_DS41_ECHO_MAX` | 5 | With NS_DS41_ECHO: echoes a step drafts at most, 1 to 7 (--opt-echo-max) | llm deepseek41 |
| `NS_DS41_ECHO_MIN` | 12 | With NS_DS41_ECHO: tokens the context's end must match there at least, 2 to 24 (--opt-echo-min) | llm deepseek41 |
| `NS_DS41_ECHO_SEQ` | unset | A bench's echo setting for each decoder in turn, cycling: `0` (none) or MIN:MAX:SHARE, comma-separated; e.g. with `llm generate --prompt-files A,A` echo off and on in one load (--opt-echo-seq) | llm deepseek41 |
| `NS_DS41_ECHO_SHARE` | 0.5 | With NS_DS41_ECHO: the share of the earlier places' votes (each by its match's length squared) an echo needs (--opt-echo-share) | llm deepseek41 |
| `NS_DS41_ECHO_STATS` | unset | `1`: a line on stderr at each generation's end with its steps, those with echoes and the echoes accepted | llm deepseek41 |
| `NS_DS41_POOL_SPIN` | 200 | Microseconds a host worker spins after its last part before it sleeps (at most 5000). A decode layer's host call comes a router readback (~0.5 ms) after the last; asleep by then, the workers cost it their wake-up (`spin_rate` bench: 1-expert calls after a 500 us gap 360 us at 200, 286-311 at 1000-1500). Bounded: idle between requests, they sleep after this long | llm deepseek41 |
| `NS_DS41_DOWN_SPIN` | unset (`NS_DS41_POOL_SPIN`) | Microseconds the host workers spin after an expert call's last products (the down matrices) before they sleep, at most 5000; `NS_DS41_POOL_SPIN` stays between the call's own runs. The next call is a layer away (its HOST_INLINE wake wakes them), so a short spin here only saves CPU and power | llm deepseek41 |
| `NS_DS41_D2H_PINNED` | unset | A one-row pass's router readback (40 a token) through a reused pinned buffer (the silo's `ns_ds41s_read_wait`): `1` waited for by cudaStreamSynchronize as before, `2` by an event made with cudaEventBlockingSync, so that the main thread sleeps rather than spins through the card's attention and router. Unset, or a silo without it: DevBuf::to_f32. The trace's `readback1 N wall W cpu C` shows the main thread's CPU time in these waits either way | llm deepseek41 |
| `NS_DS41_D2H_HYBRID` | unset | `TAIL_US`: a one-row pass's router readback through the pinned buffer (the silo's `ns_ds41s_read_hybrid`), the main thread asleep (clock_nanosleep, its timer slack 1 ns) until `TAIL_US` before its layer's average wait (1/8 of each new one) is over, then spinning as now. A sleep never runs past the average; a wait longer than it is spun. Measured slack on this box at 1 ns: overshoot p50 1.4 us, mean 2-8 us (`sleepbench`) | llm deepseek41 |
| `NS_DS41_VISION` | unset (the card sets the mmproj) | The vision projector: AtomicChat's `mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf` (llama.cpp's clip, `deepseek41v`), a path or a name beside the model; unset, empty or 0: no pictures. A picture is a span of `[start] ([image] x w, [newline]) x h [end]` positions in place of `<｜deepseek_image｜>`, its rows made by the ViT and aligner on the card in float32 (cuBLAS, no TF32) inside the prompt arena; its positions route by `blk.N.exp_probs_b_vl.bias` and take nothing from the Engram | llm deepseek41 |
| `NS_DS41_VISION_IDLE_S` | 300 | Seconds the tower's weights (0.97 GB, host memory) stay after a picture before they are dropped; 0: read from the file for each picture. They are never kept on the card: each picture copies them a block at a time into the arena | llm deepseek41 |
| `NS_DS41_VISION_DUMP` | unset | `PREFIX`: each picture's patches, ViT output and rows written as raw float32 to `PREFIX.patches.f32`, `.vit.f32`, `.rows.f32` (the check against llama.cpp's mtmd: reference/deepseek41/ds41-vis-ref.cpp) | llm deepseek41 |
| `NS_DS41_CPU_THREADS` | every CPU the process may use | Host threads of the experts the host multiplies, the drafter's too (--opt-cpu-threads) | llm deepseek41 |
| `NS_DS41_CPU_EXPERTS` | 1 | Routed experts not in VRAM multiplied by the host where they lie in page-locked RAM (8-bit activations, as llama.cpp's CPU products); 0: every one copied to the card and multiplied there in float32 (--opt-cpu-experts) | llm deepseek41 |
| `NS_DS41_PREFETCH` | 1 | `0`: no guesses; `1`: a decode step (fewer rows than a prompt pass) runs the next layer's router on this layer's input and reads the experts it picks that are in neither cache into RAM slots on a thread while this layer computes (--opt-prefetch) | llm deepseek41 |
| `NS_DS41S_MVN_R` | by the columns | The deepseek41 silo's few-row products (`NS_DS41_ROWS_SILO`): matrix rows a warp, 1, 2 or 4 (default 1 for up to 2 columns, 2 for 3 or 4, 4 for more; the same bits) | llm deepseek41 |
| `NS_DS41S_MVN_SMEM` | 0 | The deepseek41 silo's few-row products (`NS_DS41_ROWS_SILO`): the fewest columns whose activations go through shared memory, two pieces at a time for a block's 8 warps (2 rows a warp unless `NS_DS41S_MVN_R`), read from L2 once a block in place of once a warp. 0: never (the same bits; measured slower at 3 to 6 columns, faster at 8: `8` suits 8-row passes) | llm deepseek41 |
| `NS_DS41S_MVN_U` | 1 | The deepseek41 silo's few-row products (`NS_DS41_ROWS_SILO`): pieces of a row whose weights are read ahead, 1 or 2 (the same bits) | llm deepseek41 |
| `NS_DS41_SILO_ROWS` | 64 | the fewest rows a pass of DeepSeek-V4.1's dense products takes to the silo's tensor-core product (kernels/llm/deepseek41/silo, its Q8_0 and Q5_K matrices; at least 16): a pass of fewer rows, a decode step and a draft's check among them, stays on the engine's own kernels, so that those agree bit for bit. `NS_SILO=0`: never | llm deepseek41 |
| `NS_DS41_AHEAD_ROWS` | 128 | The fewest rows of a prompt pass (a scan: 32 or more) whose layers also read the next layer's uncached experts while they compute - all of them, which a shorter pass mostly does not use (a 35-token prompt's first token: 8.56 s at 32, 2.11 s at 128) | llm deepseek41 |
| `NS_DS41_SCAN_COLD` | unset | `1`: the experts a prompt pass (32 rows or more) copies to the card are held through their layer's call, then evicted first (scan-resistant insertion), so a prompt does not push out what decode keeps using; an experiment (~/try_deepseek.md step 1) | llm deepseek41 |
| `NS_DS41_SILO_DECODE` | 1 | `0`: the silo's one-row products and few-row attention off (decode and draft checks on the engine's kernels), its prompt products still on; for A/B runs | llm deepseek41 |
| `NS_DS41_SMALL_PINNED` | `0` | How each MoE layer's small arrays (expert pointers, tiles, rows, weights) reach the card. `0`: a pageable copy; the host waits behind the copy engine's queue of expert uploads (41 s of a 10K prompt). `1`: copied from a pinned ring on the stream; the host goes on, but the stream still waits behind the uploads. `2`: the card reads them in place in the pinned ring, with no copy. Prompt passes only: decode steps keep the plain copy. Same results | llm deepseek41 |
| `NS_DS41_TRACE` | unset | `1`: at each request read from its start, one stderr line of what the engine did since the last (times, the store's counts, the silo's decode calls, prompt chunks, hashes of the prompt's and of all fed tokens, slots held) | llm deepseek41 |
| `NS_DS41_STAGE_TIMES` | unset | `1`: the card waited for after each stage of a layer (mixes, attention's projections, compressor and indexer, attention's core, its output, FFN) and the wall times added up in the engine's Times line (stage_s); slower, for finding where a pass's time goes | llm deepseek41 |
| `NS_DS41_EXPERT_MATH` | q8 | `q8`: the card's routed-expert products the host's int8 ones bit for bit (activations as int8 a block of 256 with a second part where a block loses more than its share, the host's sum order), so that where an expert is multiplied does not change a result; `f32`: float32 products on the card (--opt-expert-math) | llm deepseek41 |
| `NS_DS41_CPU_ROWS` | 8 | An expert more rows of a pass take than this goes to the card (--opt-cpu-rows) | llm deepseek41 |
| `NS_DS41_UPLOAD` | 0.15 | Of the experts the host would multiply, the share copied to the card all the same (on the copy lane), so that VRAM follows what is used (--opt-upload) | llm deepseek41 |
| `NS_DS41_CTX` | 65536 | The context `nextcuda info` plans the compressed rows for (--opt-ctx) | llm deepseek41 |
| `NS_DS41_DRAFTER` | the `*DSpark*.gguf` beside the model | The DSpark drafter file; `none`: no drafts (--opt-drafter) | llm deepseek41 |
| `NS_DS41_DRAFT_MAX` | 3 | Rows of a draft block, and drafts a verify pass takes at most (at most the drafter's 5; 0: no drafts) (--opt-draft-max) | llm deepseek41 |
| `NS_DS41_DRAFT_P_MIN` | 0 | A block is cut before its first draft of a confidence below this, as llama.cpp's --spec-draft-p-min (--opt-draft-p-min) | llm deepseek41 |
| `NS_DS41_KEEP_FREE_GIB` | 12 | RAM (GiB) left to the machine and its page cache beside the page-locked experts (--opt-keep-free-gib) | llm deepseek41 |
| `NS_DS41_GPU_TIMES` | unset | `1` with `NS_PROFILE=gpu`: in prompt passes, stamps on the card's stream around each MoE layer's expert products (its wait for the store's uploads, the experts, the shared expert), summed into the `NS_DS41_TRACE` line; read after the router's sync, so no extra waits. Also every 16th one-row (decode) pass: a stamp and the CPU's time after each piece of each layer (Engram, attention's mix, projections, compressor (and the indexer's projections, its scores, the top-k after them, each its own piece), attention, output projection, the FFN's mix, both routers, the readback, the card's experts, the shared expert, the host's output on the card, the experts' sum), read at each router readback: a `gpu-dec` part of the trace line by piece, layer class (window / comp / index) and context (short / long past 4096): the card's time, the CPU's submits, the part inside the readback's wait, the card's lag behind the CPU and how often it was starved. cudaEvents only; the same outputs | llm deepseek41 |
| `NS_DS41_GROUP_CHUNKS` | `1` | K > 1: a prompt's full chunks, apart from the pass's last, run K at a time layer by layer. A layer's experts come to the card once for all K chunks, and the store keeps that layer's staged experts across them. Each extra chunk keeps ~186 MiB of VRAM for its streams and selections. The load adds this to `NS_DS41_RESERVE_MIB`, so the experts get that much less VRAM. Same results | llm deepseek41 |
| `NS_DS41_GROUP_LEND` | unset | `1` with `NS_DS41_GROUP_CHUNKS` > 1: the group's buffers become the tail of the experts' VRAM allocation, and the tail's whole slots serve as expert slots between groups (decode keeps the slots the groups cost). Before a group, the copies and the GPU's queued work are waited for, and the tail's experts are dropped from the cache. They come back empty after the group. Same results | llm deepseek41 |
| `NS_DS41_TEST_FAULT` | unset | Tests only. `WHAT:N[,WHAT:N]` makes the Nth arrival at a point fail as a real error there would: `group` (a group half-way), `take` (the tail's fence before a group), `lend` (the fence after a failed group), `copy-group` / `copy-decode` / `copy-other` (an expert's upload failing after its first matrix is queued, inside a group / in a one-row pass / otherwise), `drain` (the wait for a failed call's copies), `spawn` (a decode step's prefetch reader thread, after its RAM slots are taken), `same-slot` (not a failure: the expert whose upload failed goes back into that slot if it is still free) | llm deepseek41 |
| `NS_DS41_GROUP` | `0` | N > 0: in prompt passes, the card's experts are multiplied in groups. The experts already on the card go first, then each N experts copied now. Each group waits only for its own copies, so the products overlap the remaining uploads. Same results | llm deepseek41 |
| `NS_DS41_SHARED_FIRST` | unset | `1`: in prompt passes, the shared expert is queued before the card's experts wait for their copies. Same results | llm deepseek41 |
| `NS_DS41_RECENT8` | unset | `1`: on one-row (decode) calls, an optional upload of a host-allowed miss needs that expert used in the last 8 sweeps of the layers. It also needs at least two VRAM misses in the call, and at most one such upload per call. Credit builds at twice `NS_DS41_UPLOAD`. Prompt passes unchanged. Same results (the reviewer's round 3 trial) | llm deepseek41 |
| `NS_DS41_DECODE_TIMES` | unset | `1` with `NS_PROFILE=gpu`: the `[ds41 trace]` line adds one-row (decode) calls by bucket of host experts (0, 1–2, 3–4, 5+) and uploads (0, 1, 2+): calls, and per call the CPU's wait at the next layer's router readback, the host experts' wall time, and on the card's stream the wait for the uploads, the routed products and the shared expert (stamps read after the router's sync: no extra waits) | llm deepseek41 |
| `NS_DS41_ENGRAM_TIMES` | unset | `1`: the `[ds41 trace]` line adds the Engram table's reads, for one-row calls and prompt passes. Shown: calls, rows read, distinct rows per call (summed), seconds reading, rows slower than 30 µs (page-cache misses) and their seconds, and the rest of the Engram time | llm deepseek41 |
| `NS_DS41_IDX_SILO` | unset | `1`: a pass of 1 to 15 rows (a decode step, a draft's check) scores the indexer's keys on the silo's kernel (`silo/idx.cu`: a warp a key, a lane a head, the key read once into shared memory) in place of the engine's (a thread a key, its heads in turn). The same bits, ties too (`NS_DS41_MV_BENCH` checks them); 640 / 2,500 / 5,000 keys 13 / 19 / 36 us against 175 / 193 / 224 | llm deepseek41 |
| `NS_DS41_QKV_SILO` | unset | `1`: a pass of 1 to 15 rows runs its attention's small steps in two silo launches in place of the engine's five (`silo/prep.cu`: q_a's and kv's norms in one; after q_b, q's and kv's ropes and kv's copy into the window's ring in one). The same bits (`NS_DS41_MV_BENCH` checks qr, q, kv and the ring, a ring that wraps too); the diagnostic taps see the same values | llm deepseek41 |
| `NS_DS41_HOST_INLINE` | unset | `1`: on one-row (decode) calls, the host's int8 activations are made by the calling thread while the pool's workers wake (a run of no parts), not as a pool run of one part. The host's jobs stay in entry order (no sort, no reorder). Same products | llm deepseek41 |
| `NS_DS41_HOST_MID` | unset | On one-row (decode) calls, where the host makes each expert's middle (the gated activation and its int8 copy for down): unset, a pool run after gate and up; `1`, on the worker that finishes that expert's last gate/up part (a countdown a group), so earlier experts' middles overlap later ones' gate/up; `caller`, on the calling thread after gate and up. Same values | llm deepseek41 |
| `NS_DS41_HOST_TIMES` | unset | `1`: the `[ds41 trace]` line adds the one-row calls' host experts in pieces (seconds): int8 activations, gate and up, the middle, down, and the outputs put back in entry order | llm deepseek41 |
| `NS_DS41_MV_BENCH` | unset | `1`: `nextcuda llm kernels` also times a one-row product on layer 3's whole dense matrices, the engine's and the silo's (GB/s of weights read), and a copy on the card (the ceiling). With the silo: also a decode layer's attention products as a one-row pass launches them (q_a and kv together, q_b, o_a's 8 groups together, o_b) in each of the silo's bit-identical variants (`ns_ds41s_mv1_cfg`: rows a warp, pieces loaded ahead, warps a block, Q8_0 through shared memory), timed by stamps (`NS_PROFILE=gpu`) in short bursts over cold copies, with whether each gives the default's bits. `NS_DS41_MV_CFGS`: the variants to time (hex, comma-separated) | llm deepseek41 |
| `NS_DS41_ATT_CFGS` | all | With `NS_DS41_MV_BENCH=1`: the silo's attention variants to time, a comma list of hex codes (`HG \| E << 4 \| L << 8`: heads a block, exponentials first, global loads; `0` the default) | llm deepseek41 |
| `NS_DS41_ATT_PAIR` | unset | `1`: a pass of 1 to 15 rows runs its attention on the silo two heads a block (`silo/attn.cu` attendx_k<2>: each key's and value's row read once for both heads, the 64 heads sharing one) in place of a head a block. The same bits (`NS_DS41_MV_BENCH` checks a wrapping window, masked picks, uneven key counts, 3 rows); 64 x 512, 640 keys at pos 10,000: 147 -> 97 us, 136 keys 45 -> 33 us | llm deepseek41 |
| `NS_DS41_ATT_ROPE` | unset | `1`: a pass of 1 to 15 rows makes its attention output's inverse rope in the silo attention's own launch (`ns_ds41s_attend_rope`, with `NS_DS41_ATT_PAIR` two heads a block) in place of a rope launch after it. The same bits (`NS_DS41_MV_BENCH` checks both rope tables); its output is tapped as `attn_raw_roped` / `attn_comp_roped` (the unrotated `attn_raw` / `attn_comp` taps only with it unset) | llm deepseek41 |
| `NS_DS41_MV_CFGS` | all | With `NS_DS41_MV_BENCH=1`: the silo's decode variants to time (hex `ns_ds41s_mv1_cfg` codes, comma-separated) | llm deepseek41 |
| `NS_DS41_PLACE_TRACE` | unset | A file: every expert a layer's placement asks for, 14 bytes each (forward.rs `place_trace`: the pass, its rows, the layer, what the store did - VRAM hit, upload from RAM or after a read, host from RAM, after a read or staged - scan, host allowed, the expert, its rows), a request's start a record of layer 255; for offline cache replays | llm deepseek41 |
| `NS_DS41_PIN_GIB` | the plan's share of the machine's | Page-locked RAM (GiB) for experts at most, a server's share included: the RAM cache over the file, got as it is wanted, and (when that leaves the cache two layers) two layers' staging slots for prompt passes, made at load (--opt-pin-gib) | llm deepseek41 |
| `NS_DS41_PLAN_GPU` | 0 | The GPU whose memory `nextcuda info` plans for (--opt-plan-gpu) | llm deepseek41 |
| `NS_DS41_PROBATION` | unset | `1`: a decode step's guessed expert (`NS_DS41_PREFETCH`) that the next layer did not take is the first RAM slot reclaimed afterwards, so wrong guesses do not push out cached experts; an experiment (~/try_deepseek.md step 2) | llm deepseek41 |
| `NS_DS41_RAM_CLASSES` | `1` | How many RAM slot sizes the pinned expert cache uses (1 to 4). At 1 every slot is the largest layer's expert size; at 2 or 3 the layers are cut into size classes, each with its own slots and LRU, splitting the same bytes in proportion to the layers' sizes, so smaller layers waste less on padding and more experts fit. Results are unchanged | llm deepseek41 |
| `NS_DS41_ROWS_HG4` | 3 | With `NS_DS41_ROWS_SILO` and `NS_DS41_ATT_ROPE`: the fewest rows of a pass whose attention takes four heads a block (each key row read once for four; window + top-k at most 1024; the same bits). 0: never | llm deepseek41 |
| `NS_DS41_ROWS_HOST` | unset | `1`: the host's experts in a draft's check (2 to 8 rows) made as in a one-row call: parts of `NS_DS41_CPU_TILE` rows and the middles as `NS_DS41_HOST_MID` says, in place of 256-row parts and a run of their own. The same products | llm deepseek41 |
| `NS_DS41_ROWS_SEQ` | unset | A bench's `NS_DS41_ROWS_SILO` for each decoder in turn, cycling: `0` or `1`, comma-separated; e.g. with `llm generate --prompt-files A,A` off and on in one load | llm deepseek41 |
| `NS_DS41_ROWS_SILO` | unset | `1`: a draft's check (a pass of 2 to 8 rows) on the silo's few-row products (`ns_ds41s_mvn_many`): each (row, column) the same bits as one row at a time, the weights decoded once for the rows; a layer's q_a and kv, its o_a groups, its shared expert's gate and up and its two routers each one launch (--opt-rows-silo) | llm deepseek41 |
| `NS_DS41_ROWS_GROUP` | unset | `1`: a draft's check (a pass of 2 to 8 rows) takes the card's experts in groups as a prompt pass does (`NS_DS41_GROUP`): the experts already in VRAM first, with no wait for the layer's uploads, then the copied ones after their copies' ticket. The same products, the same bits. ~1 % on edits with echoes (2026-12-26) | llm deepseek41 |
| `NS_DS41_ROWS_GROUP_SEQ` | unset | A bench's `NS_DS41_ROWS_GROUP` for each decoder in turn, cycling: `0` or `1`, comma-separated | llm deepseek41 |
| `NS_DS41_ROUTE_SELECT` | unset | `1`: the host router's top k by selection, only those k sorted (the same experts, order and weights, ties too; `route_tests`), and the next layer's guess not sorted at all: 18.5 -> 4.6 us a row of 384 experts, two rows a layer in a decode step | llm deepseek41 |
| `NS_DS41_RESERVE_MIB` | 300 | VRAM (MiB) kept free beside the weights, the caches and the experts (--opt-reserve-mib) | llm deepseek41 |

### ling3

Ling-3.3-flash (`llm/ling3`, `kernels/llm/ling3`; docs/ports/ling33.md). `nextcuda info` plans with these and a load takes them.

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `ARMS` | `d0u0t7s1500,d1u0t7s1500,d1u1t7s1500` | `ling ab`: the settings compared in turns: drafts, units of rows, host threads, microseconds awake | ling3's example `ling` |
| `CTX` | the longest text, at least 4096 | Tokens of context planned for | ling3's example `ling`; reference/ling33 |
| `EACH` | none | `ling bench`: set: the report after each text, for it alone | ling3's example `ling` |
| `PROFILE_OUT` | none | `ling`: where the run's expert counts go, for `NS_LING3_PROFILE` | ling3's example `ling` |
| `RUNS` | 1 (ab: 3) | `ling bench`, `ling ab`: rounds over the list | ling3's example `ling` |
| `SHOW` | none | `ling bench`: set: the text written | ling3's example `ling` |
| `THREADS` | 7 | ling-ref's CPU threads | reference/ling33 |
| `LING_GEN_RE` | none | ling-ref: the graph tensors to write for the generated rows too | reference/ling33 |
| `LING_LIST` | required | ling-ref: the texts, a line each: name, file, tokens to generate, 1 for every row's logits (tabs between) | reference/ling33 |
| `LING_OUT` | required | ling-ref: where each text's directory goes | reference/ling33 |
| `LING_RE` | none | ling-ref: a pattern of graph tensor names to write for the text's rows (l_out-3: [rows][4096]) | reference/ling33 |
| `LING_REF` | ~/models/nextcuda/ling33-iq2s/work/ref | Where ling-ref is built (beside the llama.cpp fork's libraries) | reference/ling33 |
| `LING_STRINGS` | none | ling-ref: a JSON list of strings whose ids go to LING_OUT/tokenizer.json | reference/ling33 |
| `NS_LING3_AHEAD_ROWS` | 1536 | A prompt pass of this many rows on reads all of the next layer's uncached experts ahead; shorter ones read only what they use | llm ling3 |
| `NS_LING3_CPU` | the vector products where the CPU has them | `plain`: the CPU expert products one value at a time (their reference) | llm ling3 |
| `NS_LING3_CPU_SHARE` | 1 | Of a prompt's experts, the host's part: 1 as many (those few rows want) as take it as long as the others take to cross PCIe, 0 none (--opt-cpu-share) | llm ling3 |
| `NS_LING3_CPU_THREADS` | every CPU the process may use | Host threads of the experts the host multiplies, the drafter's too (--opt-cpu-threads) | llm ling3 |
| `NS_LING3_CTX` | 16384 | The context `nextcuda info` plans for (--opt-ctx) | llm ling3 |
| `NS_LING3_DENSE` | q5k | The dense matrices' types on the card: `q5k`, `q4k` or `file` (the file's Q8_0: 15.4 GiB, so the layers that do not fit a 16 GB card stay in page-locked RAM and cross for each pass: exact and slow), then exceptions by a word of the name, the last one counting (`q4k,attn_=q5k,output=file`) (--opt-dense) | llm ling3 |
| `NS_LING3_DOWN_SPIN` | 30 | Microseconds the host's workers stay awake after a layer's experts, at most 5000: 1500 with a thread a core is 3% faster on a cold machine and 4% slower on a warm one | llm ling3 |
| `NS_LING3_DRAFT` | none | The DSpark drafter's file (Xylolabs' dspark-Ling-3.3-flash-Q4_K_M.gguf): up to 4 drafts a pass, checked by the model, so the text is the same. Costs 3.3 GiB of RAM and ~0.9 GiB of VRAM (--opt-draft) | llm ling3 |
| `NS_LING3_DRAFT_MAX` | 4 | Drafts a pass checks at most, 1 to 5 (--opt-draft-max) | llm ling3 |
| `NS_LING3_DRAFT_MIN` | 0.4 | A block's drafts are taken while the drafter gives all of them together at least this chance (--opt-draft-min) | llm ling3 |
| `NS_LING3_ECHO` | 1 with `NS_LING3_DRAFT`, else 0 | `1`: drafts taken from the conversation itself where its last tokens stood before (prompt lookup), verified up to 6 rows a pass: the same text, fewer passes on copies. When `NS_LING3_DRAFT` is loaded the verify state is already present (0 extra VRAM); standalone costs a second recurrent state (265 MB of VRAM a session) and 87 MB (--opt-echo) | llm ling3 |
| `NS_LING3_ECHO_MAX` | 5 | With echo: echoes a step drafts at most, 1 to 5 (--opt-echo-max) | llm ling3 |
| `NS_LING3_ECHO_MIN` | 12 | With echo: tokens the context's end must match there at least, 2 to 24 (--opt-echo-min) | llm ling3 |
| `NS_LING3_ECHO_SHARE` | 0.5 | With echo: the share of the earlier places' votes an echo needs (--opt-echo-share) | llm ling3 |
| `NS_LING3_FOLLOW` | 1, 0 with `NS_LING3_PUSH` | A decode step copies the most wanted of a layer's experts that are not in VRAM there when its score (uses, each worth half after 12 steps) beats the least wanted one's by 2^0.25; `0`: VRAM stays as it is (--opt-follow) | llm ling3 |
| `NS_LING3_FORCE` | none | Checks: a directory of the reference's `l_out-N.f32`: each layer is fed the reference's own output of the one before (teacher forcing by layer) | llm ling3 |
| `NS_LING3_GROUP` | 4096 | Rows of a prompt each layer goes over before the next, 512 to 8192: an expert comes to the card once a layer and a group; the work memory (lent to experts between prompts) grows with it (--opt-group) | llm ling3 |
| `NS_LING3_KEEP_FREE_GIB` | 14 | RAM left to the machine beside the page-locked experts (--opt-keep-free-gib) | llm ling3 |
| `NS_LING3_LINK` | 0 | Checks: in a two-unit pass this share of the host's experts crosses to the card instead: never faster (it reads the same RAM), but it stresses the copies | llm ling3 |
| `NS_LING3_PIN_GIB` | what the machine can give | Page-locked RAM for experts at most, the two staging slabs (5 GiB) in it (--opt-pin-gib) | llm ling3 |
| `NS_LING3_POOL_SPIN` | 200 | Microseconds the host's expert workers spin after a run before they sleep (at most 5000) | llm ling3 |
| `NS_LING3_PREFETCH` | 1 | A decode step reads the experts it guesses the next layer takes (that layer's router on this one's input) while this one computes (--opt-prefetch) | llm ling3 |
| `NS_LING3_PROFILE` | `NS_EXPERT_PROFILE` | How often earlier runs used each expert (`Engine::save_profile` writes it; one made on this model: reference/ling33/expert-profile.txt): what RAM and VRAM are filled by at the load; none: some of every layer (--opt-profile) | llm ling3 |
| `NS_LING3_PUSH` | 2 with a drafter, else 0 | A decode step copies this many of the next layer's likeliest experts from RAM to the card once the host is through with this layer's, when RAM and the link are idle: the same bits | llm ling3 |
| `NS_LING3_RAM_CLASSES` | 3 | Sizes of the RAM slots, 1 to 4: more waste less on layers of smaller experts (--opt-ram-classes) | llm ling3 |
| `NS_LING3_RESERVE_MIB` | 300 | VRAM kept free beside the weights, the caches and the experts (--opt-reserve-mib) | llm ling3 |
| `NS_LING3_SKIP_FILE` | 0 | Lossy: decode leaves out an expert with less than this share of a row's weight when it lies only in the file (docs/ports/ling33.md has what it costs) (--opt-skip-file) | llm ling3 |
| `NS_LING3_SKIP_RAM` | 0 | Lossy: the same for experts in RAM (--opt-skip-ram) | llm ling3 |
| `NS_LING3_STAGES` | 0 | `1`: decode steps wait for the card after each half-layer and the report splits their time by kind (slower) | llm ling3 |
| `NS_LING3_TRACE` | none | A file for what each pass asks of the expert store (kind, layer, ids): offline replays of the caches | llm ling3 |
| `NS_LING3_UNITS` | 0 | `1`: a pass of drafts goes through the layers as two units of rows one layer apart, so that the host's and the card's work overlap: the same bits; 5% faster on a cold machine, 8% slower on a warm one (--opt-units) | llm ling3 |
| `NS_LING3_VERIFY` | 0 | Checks: `1`: passes of 2 to 6 rows can be taken back without echo on (`llm spec-check`) | llm ling3 |

### glm5next

GLM-5.3-Flash (`llm/glm5next`, `kernels/llm/glm5next`; docs/ports/glm5next.md).

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `GLM_GEN_RE` | none | Glm-ref: the same for the generated rows | reference/glm5next |
| `GLM_LIST` | none | Glm-ref: the texts, name<TAB>file<TAB>tokens to generate<TAB>logits | reference/glm5next |
| `GLM_OUT` | none | Glm-ref: the directory it writes to | reference/glm5next |
| `GLM_RE` | none | Glm-ref: a pattern of graph tensor names to write for the text's rows | reference/glm5next |
| `GLM_REF` | ~/models/nextcuda/glm53-iq2/ref | Where the pinned llama.cpp is built | reference/glm5next |
| `GLM_STRINGS` | none | Glm-ref: a JSON list of strings to tokenize | reference/glm5next |
| `NS_GLM_AHEAD` | 0 | Experts a step copies to VRAM for the next layer, on what that layer's router says of this one's state (--opt-ahead) | llm glm5next |
| `NS_GLM_CPU` | by processor | Debug: plain = the CPU's products by the plain definition, not AVX-512 VNNI (slow) | llm glm5next |
| `NS_GLM_CPU_SHARE` | 1 | Of a prompt's experts, how many the CPU multiplies while the others cross PCIe: 1 as many as should take as long, 0 none (--opt-cpu-share) | llm glm5next |
| `NS_GLM_CROSS` | 1 | Experts missing in VRAM that a step copies there and multiplies on the card, at most, a layer (--opt-cross) | llm glm5next |
| `NS_GLM_CROSS_COST` | 3 | How many experts the CPU multiplies while one crosses: more of the missing cross only while that many stay behind (--opt-cross-cost) | llm glm5next |
| `NS_GLM_DENSE` | file | The dense matrices' types on the card: file (as stored), q5k, q4k, or a list such as q4k,attn_=q5k,output=file: faster, other numbers (--opt-dense) | llm glm5next |
| `NS_GLM_DRAFT_ALL` | 0 | And while all of them together are at least this likely to be right (--opt-draft-all) | llm glm5next |
| `NS_GLM_DRAFT_FLOOR` | 0.3 | A draft is verified when the draft block gives it at least this chance (--opt-draft-floor) | llm glm5next |
| `NS_GLM_DRAFT_MAX` | 1 | Drafts a verify pass takes at most (--opt-draft-max) | llm glm5next |
| `NS_GLM_GROUP` | 8192 | Rows of a prompt each layer goes over before the next: an expert crosses to the card once for all of them; 512 to 16384, more take room from the expert cache (--opt-group) | llm glm5next |
| `NS_GLM_KEEP_FREE_GIB` | 12 | Refuse a load that would leave less of the machine's RAM free than this (--opt-keep-free-gib) | llm glm5next |
| `NS_GLM_PROFILE` | glm-5.3-flash.routes beside the model | The routing counts of earlier runs, read at the start: which experts are held in VRAM (--opt-profile) | llm glm5next |
| `NS_GLM_LINE` | 1 | The rows of a verify pass one behind the other: the card does one row's dense part while the CPU has the experts of another; 0: side by side (--opt-line) | llm glm5next |
| `NS_GLM_LINE_COST` | 5 | With NS_GLM_LINE: a missing expert crosses to the card when the row lacks this many for each that does (--opt-line-cost) | llm glm5next |
| `NS_GLM_LINE_DENSE` | 0 | With NS_GLM_LINE: the dense layers before the first of experts once for all the rows of a pass (nothing on the CPU to overlap there; with NS_GLM_MV each of their matrices read once), the same bits (--opt-line-dense) | llm glm5next |
| `NS_GLM_LINE_UNITS` | 2 | With NS_GLM_LINE: a pass of more rows than this goes as this many units of neighbouring rows one behind the other, each side by side within itself; 0: one a row (--opt-line-units) | llm glm5next |
| `NS_GLM_ECHO` | 0 | 1: drafts taken from the conversation itself where its last tokens stood before (prompt lookup), in place of the draft block's when the match is long enough (--opt-echo) | llm glm5next |
| `NS_GLM_ECHO_MIN` | 12 | With NS_GLM_ECHO: tokens the context's end must match there at least, 2 to 24 (--opt-echo-min) | llm glm5next |
| `NS_GLM_ECHO_MAX` | 5 | With NS_GLM_ECHO: echoes a step drafts at most, 1 to 5 (--opt-echo-max) | llm glm5next |
| `NS_GLM_ECHO_SHARE` | 0.5 | With NS_GLM_ECHO: the share of the earlier places' votes (weighed by their match's length squared) an echo needs (--opt-echo-share) | llm glm5next |
| `NS_GLM_ECHO_TRUST` | 0 | With NS_GLM_ECHO: echoes only while at least this share of those verified lately in the conversation were right (--opt-echo-trust) | llm glm5next |
| `NS_GLM_ECHO_MODE` | 0 | With NS_GLM_ECHO: 0 the draft block is not run when there are echoes; 1 it runs and echoes are taken when its draft is theirs (--opt-echo-mode) | llm glm5next |
| `NS_GLM_MV` | 0 | 1: the card's products of a token's rows through the engine's own kernels (glm_mv.cu): fewer, wider loads of the Q8_0 and Q4_K matrices, the attention heads with every lane busy, a unit's rows in one launch; the same bits (--opt-mv) | llm glm5next |
| `NS_GLM_LEND` | 1 | The work memory that only prompts need holds experts while it answers (--opt-lend) | llm glm5next |
| `NS_GLM_RESERVE_MIB` | 300 | VRAM kept free beside the weights, the caches and the experts (--opt-reserve-mib) | llm glm5next |
| `NS_GLM_THREADS` | the physical cores | CPU threads for the experts that are not in VRAM (--opt-threads) | llm glm5next |

### qwen4exp

Qwen3.8-Flash-Next on the Strata kernels (`llm/qwen4exp`, `kernels/llm/qwen4exp`).

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NS_QW_CHUNK` | 2048 | a prompt chunk's tokens (at least 16; ~0.4 MiB a token on each GPU) (--opt-chunk) | llm qwen4exp |
| `NS_QW_COUPLED` | 1 | 0: a sampled request's draws on the host and the drafts the draft layer's argmax (Strata's default); else on the GPU with drafts coupled to the draws (--opt-coupled) | llm qwen4exp |
| `NS_QW_CVEC` | none | control vectors applied: FILE[:SCALE],... (controlvector GGUFs: the refusal or speed projection) (--opt-cvec) | llm qwen4exp |
| `NS_QW_CVEC_DIR` | per-layer | per-layer: each layer's own direction; single:L: layer L's for all (--opt-cvec-dir) | llm qwen4exp |
| `NS_QW_CVEC_LAYERS` | 1 to the last layer | FIRST,LAST: the layers the control vector steers (--opt-cvec-layers) | llm qwen4exp |
| `NS_QW_CVEC_MODE` | project | how the control vector applies: project or add (--opt-cvec-mode) | llm qwen4exp |
| `NS_QW_EAGER` | graphs on | Debug: 1 launches every kernel as it runs, no SYCL graphs (the A/B) | kernels:qwen4exp |
| `NS_QW_EXPERT_PROFILE` | layer order | expert profile file ranking which experts fill VRAM first when not all fit (--opt-expert-profile) | llm qwen4exp |
| `NS_QW_MTP` | no drafts | the MTP draft layer: Strata's runtime directory (--opt-mtp) | llm qwen4exp |
| `NS_QW_PLE_PREFETCH` | 1 | 0: a window's per-layer embedding rows read one after another, not asked for together first (fadvise WILLNEED) (--opt-ple-prefetch) | llm qwen4exp |
| `NS_QW_PROFILE` | off | Debug: 1 prints each decode round's time by part on stderr (costs ~9%) (--opt-qw-profile) | llm qwen4exp, kernels:qwen4exp |
| `NS_QW_SPEC` | 4 | the speculative window: the token and up to N - 1 drafts (2 to 8; Strata's --spec) (--opt-spec) | llm qwen4exp |
| `NS_QW_SPEC_MIN_P` | 0.5 | a draft enters the window while at least this likely under the draft layer (--opt-spec-min-p) | llm qwen4exp |
| `NS_QW_WINDOWS` | off | Debug: 1 reads a prompt in decode windows instead of chunks (a check) (--opt-windows) | llm qwen4exp |

### qwen4

Qwen4-35B-A3B from a Basalt NVFP4 pack (`llm/qwen4`, `kernels/llm/qwen4`; [ports/qwen4.md](ports/qwen4.md)). Arch
`qwen4exp`, like Basalt's and llama.cpp's.

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NS_QW4_DRAFT_GRAPH` | 1 | 0: a draft step runs its kernels plainly instead of replaying one CUDA graph | llm qwen4 |
| `NS_QW4_DRAFT_MAP` | built in (a 248,320-token model) | A `llama-mtp-vocab-v1` shortlist the MTP draft head scores (its rows as Q4_0, built at load). Default: Basalt's Qwen4 list built into the engine (`llm/qwen4/data/qwen4-mtp-vocab.txt`, 106,056 ids: 5070 8K ~+2%, 3060 +4%); a path: that list (e.g. llamAmpere's `docs/mtp-vocab/flash_next_65536.txt`); `0`: the whole head | llm qwen4 |
| `NS_QW4_PIPESTOP` | 0.88 | Stop drafting once the drafter's top-1 probability falls below this (llamAmpere's PIPESTOP); 0: always NS_QW4_DRAFTS drafts | llm qwen4 |
| `NS_QW4_COPY_FIRST` | 4 | llamAmpere's copy-first: when the last `NS_QW4_COPY_FIRST_MIN` (8) tokens repeat an earlier stretch of the session, verify up to this many tokens copied from it instead of drafting (span starts at `NS_QW4_COPY_FIRST_START` 3, doubles on a full accept; `NS_QW4_COPY_FIRST_COOL` 2 rounds off after a poor one); 0: off | llm qwen4 |
| `NS_QW4_ECHO` | auto (1 with MTP when `NS_QW4_DRAFTS` <= 1, else 0) | O(1) bigram-hash prompt-lookup echoes (replaces `CopyFirst`'s linear scan; reuses the idle prompt arena for rollback snapshots so 0 extra expert-slot VRAM is taken): `1` forces on (including standalone `NS_QW4_DRAFTS=0` or multi-draft MTP); `0`: off (--opt-echo) | llm qwen4 |
| `NS_QW4_ECHO_MIN` | 8 | With echo: minimum matching prefix length, 2 to 24 (--opt-echo-min) | llm qwen4 |
| `NS_QW4_ECHO_MAX` | 4 | With echo: maximum echoed tokens proposed per step, 1 to 16 (--opt-echo-max) | llm qwen4 |
| `NS_QW4_ECHO_SHARE` | 0.5 | With echo: minimum share of votes an echo candidate needs (--opt-echo-share) | llm qwen4 |
| `NS_QW4_AUX` | 1 | The shared expert on a second work stream beside the routed experts (llamAmpere's aux stream; two graph branches); 0: in line | llm qwen4 |
| `NS_QW4_AIT_GEMM` | 1 | Prompt passes' routed experts (AIT3_U) as one grouped int8 tensor-core GEMM a matrix, the routes tiled by expert on the device; 0: per-expert half dequant + cuBLAS | llm qwen4 |
| `NS_QW4_AIT_GEMM_CHECK` | 0 | 1: each prompt layer's grouped-GEMM expert rows compared with the half-precision path (relative RMS printed; slow) | llm qwen4 |
| `NS_AIT_GEMM_V` | 1 | The prompt experts' grouped GEMM: 1 each warp reads the activations; 2 staged in shared memory, 8 warps a block (slower at 1,024-row chunks) | llm qwen4 |
| `NS_QW4_SPARSE_MMA` | 1 | Prompt rows' sparse attention as masked tensor-core flash attention over the selected keys; 0: the gather kernel | llm qwen4 |
| `NS_WARM_PREFILL` | 1 | After a chat reply, read the next request's known start (the reply as the template renders it, without its thinking) while the server is idle, so the next turn finds it cached; a request stops it at a chunk's end; 0: off | llm serve |
| `NS_QW4_DRAFT_MIN` | 3 | llamAmpere's adaptive draft depth: the floor (the ceiling is `NS_QW4_DRAFTS`); climbs after full accepts, drops after misses; 0: always the ceiling | llm qwen4 |
| `NS_AIT_DOWN_NS` | 2 | The experts' down product for verify passes without split-K (llamAmpere's DGROUP_M4), 2 warps a block; 4: 4 warps; 0: split-K always | llm qwen4 |
| `NS_QW4_GRAPHS_KEPT` | 8 | The most CUDA graphs kept of each kind (verify passes, draft steps); a new context bucket re-captures into the same graph (`cudaGraphExecUpdate`), the oldest dropped past this. The planner holds ~20 MiB of VRAM for each (a pass's exec ~16 MiB, its draft graph ~2): one request uses at most 5 widths | llm qwen4 |
| `NS_QW4_GRAPH_SPLIT` | 1 | 0: a decode / verify pass one CUDA graph. Default: two, split at the n-gram layer - the layers before it launched while the host joins the n-gram rows, then the rest (0.25 ms of host time before each launch hidden; -0.13 ms a pass) | llm qwen4 |
| `NS_QW4_DEVICE_SAMPLE` | 1 | 0: a sampled request's (temperature > 0, no logprobs) verify rows drawn on the host from their logits. Default: drawn on the GPU (`ns_qw4_sample`: temperature, top-p, a splitmix uniform a position from the request's seed), only the token ids read back (+14% at temperature 1.0 / top-p 0.95, +5% at 0.7 / 0.8) | llm qwen4 |
| `NS_QW4_KV_BUCKET` | 256 | The context bucket (tokens) a pass's graph is captured for | llm qwen4 |
| `NS_QW4_SELECT_OLD` | unset | 1: the indexer's top-k by 32-step bisection (the radix select it was replaced by, a check) | llm qwen4 |
| `NS_QW4_SELECT_PART` | on | A prompt's indexer top-k in partitions (Basalt's qsa_topk_part): a 256-thread block a (row, 4,096 groups) keeps its 512 best by a radix select of unique keys in registers, a block a row selects among them; the same groups as the block-a-row radix select (`NS_QW4_SELECT_CHECK=1` compares every row). 5070 115K: 0.70 -> 0.23 s. Rows past 32,768 groups (131K tokens) or k past 512: the radix select. `0`: the radix select | llm qwen4 |
| `NS_QW4_SELECT_CHECK` | unset | 1: each partitioned selection checked against the radix select row by row (stderr; slow) | llm qwen4 |
| `NS_QW4_PLE_DEBUG` | unset | 1: each n-gram gather's rows and milliseconds on stderr | llm qwen4 |
| `NS_QW4_SELECT_SPLIT` | 1 | 0: the indexer's top-k a block a row; 1: llamAmpere's two-stage split (chunks keep their top k in parallel, one block a row picks from the candidates; exact) once a row has 16 k groups | llm qwen4 |
| `NS_QW4_IDX_MMA` | 1 | 0: the indexer's scores on the float cores (a warp a row and group); 1: on the tensor cores (prompt rows 32 x 64 groups a block, decode rows 8 x 128) | llm qwen4 |
| `NS_QW4_IDX_TC` | on | A prompt's indexer scores by Basalt's scorer (block_scores_bf16_kernel, on our half keys): 32 rows' 4 heads as A fragments in registers, stages of 64 groups double-buffered through registers, two blocks an SM, only a row's complete groups written. 5070 115K: 0.92 -> 0.33 s, ~6,200 -> ~6,450 tok/s; KL unchanged. `0`: the 32 x 64 tiles below | llm qwen4 |
| `NS_QW4_IDX_TILES` | 8 | With `NS_QW4_IDX_TC=0`: the 32 x 64 tiles a block of the tensor-core scores (the rows' queries loaded once for them; only the tiles below the block's last row's complete groups) | llm qwen4 |
| `NS_QW4_KV` | f16 | The attention cache: f16 half rows, or sjk4 (also sjkvarn4, 4) llamAmpere's SJ-KVaRN 4/4 sealed records (~6 KiB a token against 28). The Ampere card preset sets sjk4 | llm qwen4 |
| `NS_QW4_SJ_TAIL` | 4096 | sjk4: the newest positions kept as f16 rows, never sealed (llamAmpere's staging tail; at least 16) | llm qwen4 |
| `NS_QW4_SJ_RING` | tail + chunk + 384 | sjk4: the f16 ring's rows (at least the tail, a prompt pass and three groups) | llm qwen4 |
| `NS_QW4_SJ_DRAFT` | f16 up to 128K | sjk4: the MTP layer's cache: 0 always f16 rows, 1 always sealed; unset: f16 for sessions up to 131,072 tokens (sealed, drafts lose ~10% of their acceptance) | llm qwen4 |
| `NS_QW4_SJ_ITERS` | 16 | sjk4: the sealing's balancing iterations | llm qwen4 |
| `NS_QW4_SJ_ROWS` | 1 | sjk4 prompt rows: 1 a block a (row, KV head) over the row's own keys on the tensor cores; 0 the masked kernel over the 16-row blocks' unions (slower past ~8K) | llm qwen4 |
| `NS_QW4_SJ_UNION` | 1 | sjk4 prompt rows: the chunk's selected positions packed and decoded once (needed by NS_QW4_SJ_ROWS); 0: the selected 32-key tiles decoded, the masked kernel | llm qwen4 |
| `NS_QW4_SJ_INKERNEL` | 0 | sjk4 check: 1 = the masked prompt attention decodes the records itself (no packed buffer) | llm qwen4 |
| `NS_QW4_SJ_DEBUG` | unset | Debug: prints each sjk4 prompt pass's union size and live tiles (with NS_QW4_SJ_ROWS=0) | llm qwen4 |
| `NS_QW4_SJ_ROWS_CHECK` | unset | Check: each sjk4 prompt pass's per-row attention against the float kernel (rel RMS, max abs) | llm qwen4 |
| `NS_QW4_MTP_ROWS` | the pass | The MTP layer's cache rows a piece behind a prompt pass (was 64) | llm qwen4 |
| `NS_QW4_TIME_MTP` | unset | 1 with `NS_QW4_TIME`: the MTP draft step's parts timed too | llm qwen4 |
| `NS_QW4_PIPESTOP_SURV` | 0.70 | ... or once the survival estimate prod(0.25 + 0.75 q) falls below this | llm qwen4 |
| `NS_QW4_PROF` | unset | Prints the wall time per step: verify pass by rows and the draft call, every 64 steps | llm qwen4 |
| `NS_QW4_REPLAY` | 1 | 0: a decode / verify pass re-captures its graph each time instead of replaying the kept one | llm qwen4 |
| `NS_QW4_TIME_PROMPT` | unset | With NS_QW4_TIME: count prompt passes too | llm qwen4 |
| `NS_QW4_GDN_SCAN` | 64 | Prompt passes of at least this many rows take qwen4's own DeltaNet scan (one decay a head, the next row fetched early, four columns' warp sums at once: the same bits as KDA's, 1.67 -> 0.91 s of a 28K prompt); 0: KDA's scan throughout | llm qwen4 |
| `NS_QW4_GDN_COLS` | 4 | qwen4's DeltaNet scan: value columns a warp (1, 2, 4 or 8; 4 has the shared warp sums) | llm qwen4 |
| `NS_QW4_GDN_CHECK` | unset | Check: 1 runs KDA's scan beside qwen4's on each prompt pass and prints the difference | llm qwen4 |
| `NS_QW4_MTP_EH8` | unset | 1: the MTP layer's input product eight rows at a time on prompt passes too (before: 512 products a 1,024-row chunk) | llm qwen4 |
| `NS_QW4_MTP_ATTEND` | unset | Check: 1 makes the MTP layer's cache rows attend as well (their output is unused; by default they only store their keys and values) | llm qwen4 |
| `NS_QW4_MV_RO` | unset | Output rows per block of the short decode products (1: one; 2: two; 4: four). Unset: two at T 2..4, four at T 5..8: HC gate at 5 rows 17.62 -> 17.36-17.52 ms a pass | llm qwen4 |
| `NS_QW4_EXACT5` | 1 | 0: the 5-row verify pass (four drafts) through the 8-row kernels (short products, warp products, HC up-mix) instead of exact 5-row ones (17.36 -> 17.04 ms a pass) | llm qwen4 |
| `NS_QW4_HC_Q8` | 0 | N > 0: the HC gate at N rows and more on Q8_1 (int8) activations with dp4a (`hc_q8_k`): 0.15-0.3 ms a pass faster at 3-5 rows, 0.3-0.5% relative difference on the gate; off because chat x3 accepted fewer drafts (812 -> 769 of ~1030) | llm qwen4 |
| `NS_GRAPH_FP` | unset | 1: fingerprint captured graphs' kernel parameters and print what changes between captures (turns replay off) | ns |
| `NS_QW4_ADAPT` | 1 | 0: the experts' VRAM slots stay as the load filled them (by the profile) instead of following what decode routes to | llm qwen4 |
| `NS_QW4_ADAPT_EVERY` | 1 (16 on a link under 4 GB/s) | Decode passes between two reads of the routing counts (each may copy experts into VRAM) | llm qwen4 |
| `NS_QW4_CHUNK` | 16384 (NVFP4 lending), else 512 | A prompt pass's rows (32..16384) (--opt-chunk). A pass longer than `NS_QW4_SUB` runs each layer's parts a sub-chunk at a time, only the streams the pass's size: each host expert crosses the bus once a pass (Basalt's 16K-row passes; 5070, 24,850-token prompt: 1,941 -> 3,038 tok/s at 2048 -> 16384, the same text) | llm qwen4 |
| `NS_QW4_SWAP_BEHIND` | 1 | The expert cache's swaps: the next decode pass waits only for the tables (the evicted and incoming experts on their host copies); the copies into the slots and the slot pointers follow while it runs. 0: it waits for every copy | llm qwen4 |
| `NS_QW4_MOE_ROWS` | 8192 | A long prompt pass's MoE rows a launch (the FFN half's input rows kept for the whole pass) | llm qwen4 |
| `NS_QW4_FP4_TMA` | 1 | A prompt's FP4 experts on Basalt's TMA products (a persistent grid, the weights by tensor maps; the same logits: KL to the reference unchanged); 5070, 24,850 tokens: the expert GEMMs 478 -> 364 ms. 0: the silo's own kernels | the qwen4 silo |
| `NS_QW4_DENSE_I8` | on | A long prompt pass's quantized dense products on the qwen4 silo's int8 tensor cores (Blackwell): a layer's matrices to int8 rows once for all its sub-chunks (`NS_QW4_I8_CACHE_MIB`), the activations to two int8 terms (~16 bits). 5070: GEMMs 2.41 -> 1.61 s of a 28K prompt, 4,115 -> 4,195 tok/s, 59K 4,350 -> 4,425, KL 0.028. `0`: the half GEMMs | llm/qwen4 |
| `NS_QW4_I8_CACHE_MIB` | 64 | The room a long prompt pass keeps for a layer's int8 matrices (`NS_QW4_DENSE_I8`; a 35B-A3B layer's 37-43 MiB); matrices past it are converted for each product | llm/qwen4 |
| `NS_QW4_FIRST_PASS` | 4096 | A prompt longer than a pass (16K rows): its first pass this many rows (Basalt's short first chunk), so the second layer's n-gram rows of the next pass are read from the file while it runs, not waited for after the first layer. 5070: 28K 4,530 -> ~4,900 tok/s, 59K 4,780 -> ~5,000 (2048 and 8192 slower). `0`: passes of 16K from the start | llm/qwen4 |
| `NS_QW4_I8_TWO` | 0 | The int8 products' activations: one int8 term (Basalt's W8A8) in every product but the hyper-connection reads' (their input the streams' 8,192 normed values, which keep two terms: one there cost KL 0.029 -> 0.033). 5070: 28K ~5,530 -> ~5,740 tok/s, 59K ~5,450 -> ~5,930; KL 0.027 either way (six runs each). `1`: two terms everywhere | llm/qwen4 |
| `NS_QW4_HC_MIX` | on | A long pass's hyper-connection up product and the streams' mix in one int8 kernel (the matrix's rows interleaved by stream, the mix in the epilogue; `hc_mix_k`'s 0.28 s of a 28K prompt and the up rows never written). `0`: the product, then `hc_mix` | llm/qwen4 |
| `NS_QW4_STAGE_AHEAD` | on | Once a prompt layer's expert kernels are queued, the layer after next staged into the half they free (its copies wait for them on the GPU), so the copy engine never idles between layers. 5070: 913 tokens ~1,465 -> ~1,750 tok/s, longer prompts unchanged. `0`: the next layer's staging alone, at its first MoE | llm/qwen4 |
| `NS_QW4_MOE_COMB` | on | `0`: a prompt's FP4 experts written a row each and summed after (the K-way finish); else (on Basalt's TMA products) the combine folded into the down product's epilogue, each token's experts added where they land | llm/qwen4 |
| `NS_QW4_GDN_CHUNK` | 1 | A prompt pass's DeltaNet on the silo's chunked kernels (Basalt's: 16-token chunks on the tensor cores; Blackwell); 0: qwen4's scan | llm qwen4 |
| `NS_QW4_DEC_TAIL` | 1 | A prompt's precise rows (65+ under the FP4 threshold: its tail, a short prompt) on the silo's integer kernels; 0: the float kernels (913 tokens 1.4 -> 1.1 s) | llm qwen4 |
| `NS_QW4_TAIL_PASS` | unset | 1: the precise tail a prompt pass of its own (before: a whole pass more); default: the last pass's MoE splits there | llm qwen4 |
| `NS_QW4_STAGE_DEBUG` | unset | Debug: each prompt layer's expert staging and MoE call printed | llm qwen4 |
| `NS_QW4_SUB` | 2048 | The rows a layer's parts run at once within a longer prompt pass (the arena and the sealed cache's ring are sized by it) | llm qwen4 |
| `NS_QW4_LEND_KEEP` | 16 | NVFP4 lending: expert slots a layer decode keeps at least (the lent arena and staging may take the rest of the slab) | llm qwen4 |
| `NS_QW4_LEND` | 1 | NVFP4: prompt passes past 64 rows run in the experts' coldest VRAM slots (their arena and staging), the experts copied back when decode resumes; 0: an arena and staging of their own (fewer experts in VRAM) | llm qwen4 |
| `NS_QW4_EXACT` | 0 | Check: 1 = no product rounds its activations (float32-row kernels, else the matrix expanded to float32 and cuBLAS): the engine against the reference without the Q8_1 / int8 rows | llm qwen4 |
| `NS_QW4_EXPERTS_VRAM` | as many as fit | Experts in VRAM slots at most (0: every expert read from host memory: a measurement) (--opt-experts-vram) | llm qwen4 |
| `NS_QW4_FUSE` | 1 | 0: one-row passes through the separate launches (7 a hyper-connection read, 14 a DeltaNet) instead of the fused ones (3, 8) | llm qwen4 |
| `NS_REPORT_EACH` | 0 | 1: an llm server logs its engine's report after each request (with `NS_QW4_TIME=1` and `NS_QW4_TIME_PROMPT=1`: where a prompt's time went); the way to read it where there is no control socket (Windows) | serve (llm) |
| `NS_QW4_HOST_EXPERTS` | `cpu` for an NVFP4 pack, else by the link | Where the experts with no VRAM slot run: `gpu` (read in place from host memory), `cpu` (computed from their host copy: IQ4_XS / Q4_K, NVFP4 - decode's through the ring, graphs kept) or `split` (a GGUF: the CPU for decode, the GPU with staging for prompt passes; the silo's lovelace variant sets it) (--opt-host-experts); default `cpu` when a 32 MiB copy to the card runs under 4 GB/s (the 3060's PCIe x1 slot) | llm qwen4 |
| `NS_QW4_PROMPT_MM` | half | A prompt's products of a type without the int8 tiles (Q5_K: a UD-IQ4_XS file's DeltaNet projections; Q5_K / Q8_0 rows of an NVFP4 pack): `half`, the matrix expanded to half and one GEMM (38 -> 3 ms a layer of a 4,096-row pass on an Ada card; a 28K prompt 3,825 -> 4,110 tok/s on the 5070, KL unchanged), or `rows`, the decode products eight rows a launch | llm/qwen4 |
| `NS_QW4_STAGE_ORDER` | early | When a prompt layer starts the next layer's staging copy: `early`, before its own uploads and kernels, or `late`, after they are queued - where the driver runs a stream's small copies behind the copy lane's large one (Windows / WDDM) an early copy holds the layer back until it is done (the lovelace variant sets `late`: 1,474 -> 2,094 tok/s on an 8K prompt) | llm/qwen4 |
| `NS_QW4_MOE_SILO` | 1 | 0: a prompt's routed GGUF experts by the engine's own path even where the silo's variant has an op for them (`ns_qw4s_gguf_moe`); `NS_QW4_MOE_SILO_CHECK=1` runs both and prints their difference a layer, `NS_QW4_MOE_SILO_TRACE=1` what the op was given | llm/qwen4 |
| `NS_QW4S_MOE_TIME` | 0 | 1 (a check: syncs): the lovelace variant's experts op prints its parts' times (expand, gate + up, down) every 40 calls | the qwen4 silo's lovelace variant |
| `NS_QW4_CPU_PIN` | unset | 1: the CPU experts' pool workers and the ring thread each pinned to a core (Linux; slower on the 8-vCPU VM: off) | llm qwen4 |
| `NS_QW4_CPU_VNNI` | 1 | 0: the CPU's NVFP4 experts without AVX512-VNNI's dpbusd (AVX2's maddubs + madd) | llm qwen4 |
| `NS_QW4_CPU_OLD` | unset | Check: 1 = the CPU's NVFP4 experts through the generic row-at-a-time path | llm qwen4 |
| `NS_QW4_ROWS_SILO` | 1 | 0: the n-gram rows read by the engine even where the silo's variant has its own reader (`ns_qw4s_rows_read`) | llm qwen4 |
| `NS_QW4_CPU_CHECK` | 0 | Check: 1 = with the GPU computing every expert, the CPU's products for every pair too, the largest difference printed a layer | llm qwen4 |
| `NS_QW4_CPU_THREADS` | half the CPU's threads | Threads for the CPU's experts (they spin through a decode layer: more than half starves the thread driving the GPU) | llm qwen4 |
| `NS_QW4_PLE_CACHE` | 1048576 | The n-gram table's rows kept in RAM once read (raw, ~90 B each: ~90 MB; Basalt's row cache): a decode pass waited ~1 ms for its rows from the file; 0: none | llm qwen4 |
| `NS_QW4_HOST_HEADROOM_MIB` | 6144 | Host memory a load leaves available after pinning every expert's host copy; a load that would leave less is refused with the sizes (page-locked memory cannot be reclaimed and the n-gram table's reads need the page cache: the Cyber Q6_K GGUF's 24.6 GiB on a 31 GB box made it unreachable for 35 minutes) | llm qwen4 |
| `NS_QW4_IO_THREADS` | 128 | Threads reading a pass's n-gram rows from the file at once (a decode token's 16 rows mostly miss the page cache; a prompt's on a host whose page cache cannot hold the 21.8 GB table wait on the SSD's queue depth: 5070 8K, the second layer's wait 175 ms at 16, none at 128, ~4,530 -> ~4,780 tok/s) | llm qwen4 |
| `NS_QW4_INK_MV` | 0 | Experiment: 1 = the F32 / BF16 / Q8_0 decode products through inkling2's kernel instead of this engine's | llm qwen4 |
| `NS_QW4_PROMPT_INT8` | 0 | Experiment: q8 = only the Q8_0 matrices on the int8 tiles (+3%); 1 = a prompt's dense products on qwen35's int8 tiles (activations rounded to 8 bits: +6% perplexity at 3K tokens) instead of half GEMMs | llm qwen4 |
| `NS_QW4_DRAFTS` | 1 | Tokens the MTP layer drafts a step (at most 3; 0: none) (--opt-drafts). `NS_QW4_MTP_SWAP=1` reads `eh_proj` the other way round (a check) | llm qwen4 |
| `NS_QW4_MTP_FILE` | the first `mtp-*.gguf` beside the model | The MTP layer for a model without one (the NVFP4 pack): unsloth's standalone `mtp-Qwen4-35B-A3B-*.gguf`, its `blk.40` taken (--opt-mtp-file) | llm qwen4 |
| `NS_QW4_VISION` | the first `mmproj*.gguf` beside the model | The vision tower (Qwen3-VL's, unsloth's `mmproj-F16.gguf`); 0: no pictures (--opt-vision) | llm qwen4 |
| `NS_QW4_VISION_IDLE_S` | 300 | Seconds the tower's weights (0.84 GiB, host memory) stay after a picture before they are dropped; 0: read from the file for each picture. They are never kept on the card: each picture uploads them a block at a time into the arena (--opt-vision-idle-s) | llm qwen4 |
| `CLOCK_THREADS` | qwen4 test only (cpu.rs, the ignored expert-product clock): threads in the pool (default 8) |
| `CLOCK_ARM` | qwen4 test only (cpu.rs clock): 1 arms the pool before each call |
| `NS_QW4_RING` | 1 | A decode pass's CPU experts through a ring (Basalt's doorbell: the GPU posts each layer to pinned memory, a host thread answers, one GPU thread waits; the host launches the whole pass without stopping); 0: the oldest path, a blocking read and upload a layer. Exact; nsys: the GPU's idle 11.5 -> 3.8 ms a token, wall-clock within noise of the per-layer pinned wait it replaced (53.1 vs 54.2 tok/s, 4 prompts) | llm qwen4 |
| `NS_QW4_PROFILE` | `NS_EXPERT_PROFILE`, else expert-profile.qw4, else the pack's `.prof` beside the model | The expert profile that decides which experts the load puts in VRAM (Basalt's format) (--opt-profile) | llm qwen4 |
| `NS_QW4_RESERVE_MIB` | 600 | VRAM left free after the context and the experts are placed (--opt-reserve-mib), besides the kept graphs' room (`NS_QW4_GRAPHS_KEPT`) | llm qwen4 |
| `NS_QW4_ROWS` | off | Check: N = forward_rows reads its rows in passes of at most N (1: the decode path for every row) | llm qwen4 |
| `NS_QW4_STAGE` | 512 (NVFP4: a whole layer a half), 192 (GGUF) | Experts' room in VRAM for a prompt pass's host experts: two halves, the next layer's host experts copied on the copy lane while a layer computes (0: read in place). NVFP4: in the lent slots (NS_QW4_LEND) | llm qwen4 |
| `NS_QW4_SPARSE_V1` | 0 | 1: QSA's sparse attention a block a query head (the first kernel) instead of a block a KV head shared by its query heads (8x less of the cache read; 99 -> 55 ms a layer for a 2,048-row chunk on the A5000) | kernels:llm (qwen4) |
| `NS_QW4_SPARSE_CHECK` | 0 | Check: 1 = the sparse attention through both kernels, the largest difference printed a pass (2.4e-6 of values up to 4 measured) | kernels:llm (qwen4) |
| `NS_QW4_SPARSE_DEC_MMA` | 1 | Decode / verify rows' sparse attention (8 query heads a key head) on the tensor cores: the selected keys of each split staged to half (sealed records decoded there), scores and values as m16n8k16 products; 0: the CUDA-core split kernel. 5 rows a pass 18.49 -> 17.77 ms; prose ~10K +6% | kernels:llm (qwen4) |
| `NS_QW4_HC_SPLIT` | 2 | The hyper-connection read's newer kernels, a bit mask: 1 the gate product split over K (512-column chunks, slower in the graphs), 2 the up-mix a warp a column (8 lanes a stream; 5 rows 19.0 -> 18.1 ms a pass) | kernels:llm (qwen4) |
| `NS_QW4_HC_SPLIT_MIN_T` | 2 | The fewest rows a pass that takes NS_QW4_HC_SPLIT's kernels (one row: the old ones, 0.1 ms a pass faster) | kernels:llm (qwen4) |
| `NS_QW4_HC_CHECK` | unset | Check: 1 = each of NS_QW4_HC_SPLIT's kernels against the old one (max abs, rel RMS; ~1e-7 measured). Syncs: not under a graph capture | kernels:llm (qwen4) |
| `NS_QW4_HC_FUSE` | 0 | 1: the hyper-connection read in two launches, the streams' RMS norm folded into the gate (llamAmpere's atomic-arrival finish). Faster under NS_QW4_TIME, 0.1-0.5 ms a pass slower in the graphs | llm qwen4 |
| `NS_QW4_HC_SL` | 1 | Verify rows (t > 1): the gate's rows written [t][rank] then [t][hc], so the injection weights need no copy (80 copy nodes a pass gone); 0: one row after another and a copy | llm qwen4 |
| `NS_QW4_SJ_HOST` | past 64K context | The sjk4 sealed records in pinned host memory, read by the GPU over the bus (VRAM for experts; the ring and sink stay on the card). 494K: 6,418 -> 9,032 experts in VRAM, decode 48.6 -> 85.8 tok/s, prompt -5%; 128K: decode +5%, prompt -3.5%. 1 always, 0 never | llm qwen4 |
| `NS_QW4_SJ_HDR` | 1 | With records in host memory, their scales mirrored in VRAM (36 bytes a token a layer), so a decode step's keys read only their codes over the bus. 256K context, 5-row pass: sparse attention 6.8 -> 4.3 ms. 0: off (the hot pool needs it) | llm qwen4 |
| `NS_QW4_SJ_POOL` | 32768 | With records in host memory, a hot pool of their codes in VRAM (llamAmpere's QSA CLOCK paging): each decode pass's selections copied into cells once, read there while they stay selected (CLOCK hand, cells used by the pass kept). Cells a sealed cache (~16 MiB each at 32,768); 0: none. 256K context: sparse attention 320 -> 131 ms (records on the card: 95), decode 127 -> 136 tok/s, text identical | llm qwen4 |
| `NS_QW4_SKIP` | unset | Timing ablation only (wrong output): parts of a pass of at most 8 rows left out, comma-separated - hcr, hcw, gdn, qsa, moe | llm qwen4 |
| `NS_QW4_HC2` | 1 | The hyper-connection read at 1 to 4 rows in 2 launches (`ns_qw4_hc_read2`: the norm folded into a split-K gate whose warps copy their own weights with cp.async and compute each piece as it lands, the up-mix normalizing on the fly). 0: the 3-launch kernels. A5000, 80 reads in a graph: 1 row 23.3 -> 17.9 us, 2 rows 26.3 -> 22.3, 3: 30.6 -> 28.4, 4: 34.4 -> 32.0; decode +2.8% without drafts, +1.3% with (4 prompts). Results differ from the old kernels by float rounding | llm qwen4 |
| `NS_QW4_TWICE` | unset | Timing check: these pure parts of a pass run twice, comma-separated - hcr, hcnorm, hcgate, hcmix, proj, moex, moegu, moedn, shared, sparse, head. Output and routing unchanged (unlike NS_QW4_SKIP), so the pass's extra time is the part's real cost inside the graphs. A5000, 1-row pass 11.45 ms: experts 2.04 (gate+up 1.17, down 0.61), HC read 1.90 (norm 0.30, gate 0.52, mix 0.73), DeltaNet projections 1.82, head 1.17, sparse attention 0.31, shared 0.25 | llm qwen4 |
| `NS_GRAPH_COUNT` | unset | 1: each captured graph's node count by kind (the first 12); 1n: and its kernels by name | kernels:ns |
| `NS_ARENA_TRACE` | unset | 1: a backtrace at each arena spill (an allocation past the arena, made in plain device memory) | core |
| `NS_ROWS_BENCH` | 1..8 | `--rows-bench`: the row counts timed, comma-separated (e.g. 1,2,5 or 1,16,32; any count) | cli |
| `NS_QW4_SWAPS` | 128 (4 on a link under 4 GB/s) | Experts copied into VRAM at most each time the routing counts are read | llm qwen4 |
| `NS_GGUF_SIDECAR` | - | further GGUF files (paths split by `:`) whose tensors join a language model's own, the metadata staying the model's: llamAmpere's Qwen4 files keep the per-layer embedding table in a file of their own (a card lists it under `files` and passes `{key}`) | llm |
| `NS_QW4_GRAPH` | 1 | 0: decode and verify passes launched kernel by kernel, not captured and replayed as CUDA graphs | llm qwen4 |
| `NS_QW4_GRAPH_DEBUG` | unset | Debug: set, each graph capture and replay logged (its key, bucket and node count) | llm qwen4 |
| `NS_QW4_AIT_MMA` | 1 | 0: an ATX file's AIT3U experts of a decode pass (at most 64 pairs) through the per-pair kernel, not the tensor-core one | llm qwen4 |
| `NS_PRESETS` | set by the catalog | A model card's presets as JSON (`{"presets": {NAME: {"env": {...}, "recommended_for": a match rule}}, "recommended": NAME}`), passed to the engine process, which applies one | cli |
| `NS_PRESET` | unset | The card preset to apply by name (else the first recommended for every GPU of the load, else the card's `recommended`) | cli |
| `NS_QW4_ADAPT_DECAY` | 0.9 | The expert cache's memory: a decode pass's routing counts weigh decay^age in the scores that decide the swaps. 5070, NVFP4, a fresh load (2026-12-10): after a ~25K prompt 0.9 92.9 tok/s, 0.95 91.3, 0.99 84.2; after a short one all within 118-119; 3060, UD-IQ4_XS after ~25K: 0.9 62.0, 0.99 64.0 (deepthought's A5000, ATX: 0.99 cost 6-11%) |
| `NS_QW4_HOSTPROF` | unset | Debug: a decode pass's host times (before the launch, the n-gram wait, the read back, adapt), every 256 passes | llm qwen4 |
| `NS_QW4_HC_BF16` | 0 | 1: a Basalt pack's hyper-connection matrices as BF16; 0: as Q8_0 at load (half the bytes a decode token reads of them; 5070: 105.6 -> 110.8 tok/s, 181 more experts in VRAM, KL 0.0224 against 0.0250) | llm qwen4 |
| `NS_QW4_RING_GRAPH` | 1 | 0: a decode pass with the CPU's ring not run as a CUDA graph (the ring's kernels read the pass's number from mapped memory, so a kept graph serves every pass) | llm qwen4 |
| `NS_QW4_RINGPROF` | unset | Debug: the CPU ring's experts and time a layer, every 4,096 layers | llm qwen4 |
| `NS_QW4_MATS` | unset | Debug: the dense matrices' types and sizes at load (layers 0 and 3, the head) | llm qwen4 |
| `NS_QW4_Q6_DP4A` | 0 (the NVFP4 card: 1) | 1: Q6_K decode / verify products (8 rows or fewer) on int8 activations with dp4a (5070: 110.9 -> 116.8 tok/s; KL to transformers 0.0221 -> 0.0270) | llm qwen4 |
| `NS_HGEMM` | cuBLAS when it is there | `own`: the half prompt products (and nsd's, without cuBLAS) on this library's own tensor-core GEMM (kernels/ns/ns_hgemm.cu: on the 5070's prompts as fast as cuBLAS, bit for bit the same on the large products) | llm, kernels |
| `NS_HGEMM_CHECK` | unset | Debug: each half prompt product's shape once, our GEMM against cuBLAS's (the largest difference) | kernels |
| `NS_NO_CUBLAS` | unset | 1: the kernels act as if cuBLAS were not installed (what a single-model program packed without it meets: ns_cublas_lazy.cu) | kernels |
| `NS_QW4_DEC_SILO` | 1 | With the qwen4 silo: decode's and verify's NVFP4 experts on its integer kernels (int8 activations, dp4a; decmoe.cu); 0: the engine's float kernels | llm qwen4 |
| `NS_SCORE_STEP` | 64 | `llm generate --score`: the rows a scoring pass (16 or fewer: the decode / verify kernels) | cli |
| `NS_QW4_FP4_TAIL` | 511 | With the FP4 silo: a prompt's last this-many tokens a pass of their own under NS_QW4_FP4_ROWS, not rounded to FP4 (0: every pass of the prompt in FP4) | llm qwen4 |
| `NS_QW4_FP4_ROWS` | 512 | Passes of this many rows or more run the NVFP4 pack's routed experts on the qwen4 silo's FP4 tensor cores (Blackwell, W4A4; `NS_SILO=0` turns the silo off) | llm qwen4 |
| `NS_QW4_TIME` | 0 | Debug: 1 syncs the GPU between a pass's parts and prints each part's time with the report | llm qwen4 |

### qwen35

Qwen3.8-27B dense (`llm/qwen35`, its silo `kernels/llm/qwen35/silo`).

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NS_NH_CHUNK` | 2048 (1024 over several GPUs) | A prompt pass's rows in the nemotronh engine (--opt-chunk) | llm nemotronh |
| `NS_NH_DRAFTS` | 2 | Tokens the nemotronh engine drafts a step with its MTP block (at most 7; 0: none; the MTP block needs its silo) (--opt-drafts) | llm nemotronh |
| `NS_NH_HOST` | auto | MoE layers (from the last back) whose experts the nemotronh engine keeps in pinned host memory on one GPU (default: as few as fit; the draft block's first) | llm nemotronh |
| `NS_NH_PIPELINE` | 1 | 0: a prompt of several chunks over several GPUs (the layers split, `NS_SPLIT`) chunk after chunk, not as a pipeline (each GPU on its own chunk at once: the same logits) | llm nemotronh |
| `NS_NH_DEV_ROUTE` | 1 | 0: a decode pass's MoE routing (top 6 of 128 by sigmoid plus bias, the weights) on the host after reading the router back, rather than on the GPU (`ns_nh_route`) when the layer's experts are in VRAM | llm nemotronh |
| `NS_NH_PEER_HAND` | 1 | 0: a decode pass's rows read back to the host and uploaded to the next GPU, rather than a copy ordered on the GPUs only (the host queues the next GPU's work meanwhile) | llm nemotronh |
| `NS_NH_GRAPH` | 1 | 0: a decode pass's layers launched kernel by kernel, rather than captured as CUDA graphs (the instantiated graphs kept and updated each token) when every layer's work stays on the GPU | llm nemotronh |
| `NS_NH_STATIC_GRAPH` | 1 | 0: re-capture and `cudaGraphExecUpdate` each decode pass instead of replaying a static decode graph with device-side position (`pos_dev`) | llm nemotronh |
| `NS_NH_GRAPH_LAYERS` | 4 | layers a decode graph holds (the first holds one: the GPU starts on it while the host captures the next) | llm nemotronh |
| `NS_NH_GPU_PICK` | 1 | 0: a greedy decode reads the logits back and takes the argmax on the host, rather than on the GPU (4 bytes read back) | llm nemotronh |
| `NS_NH_ADD_RMS` | 1 | 0: a decode pass's residual add and the next layer's norm as two kernels, not one | llm nemotronh |
| `NS_NH_SSM_WARP` | 1 | 0: decode's Mamba-2 scan by a block a row (`ssm_k`) rather than a warp a row (`ssm_warp_k`) | kernels:llm |
| `NS_NHS_ATTN_DEC` | 1 | 0: a decode row's attention by the prompt kernel (`attn_part_k`) rather than the silo's decode kernel (`attn_dec_k`: a thread a key, splits of 256 keys) | llm nemotronh |
| `NS_NHS_ATTN_TC` | 1 | 0: disable the nemotronh silo's FP16 tensor-core prompt FlashAttention (`attn_tc_prompt_k`) and fall back to scalar `attn_part_k` | kernels:nemotronh silo |
| `NS_NHS_PGEMM` | 1 | 0: disable the nemotronh silo's grouped FP16 tensor-core prompt MoE GEMM (`moe_prompt_k`) and fall back to per-expert dequant + cuBLAS | llm nemotronh |
| `NS_NH_PROFILE` | off | Debug: 1 waits for each kernel of the nemotronh engine and times it by name (the wall time it costs, launch overhead included; the waits slow the pass), the table printed after a run | llm nemotronh |
| `NS_NH_BORROW` | 1 | 0: a long prompt does not borrow VRAM from the hot experts' tail for its passes (it then keeps only NS_NH_RESIDENT_ROWS a pass) | llm nemotronh |
| `NS_NH_COPY_BATCH` | 1 | 0: a layer's staging copies one by one, not in one ns_stream_copy_batch (cudaMemcpyBatchAsync) when the core library has it | llm nemotronh |
| `NS_NH_COPY_LANE` | 1 | 0: decode's staging copies on the GPU's stream rather than copy lane 1 (so the experts already in VRAM no longer multiply meanwhile) | llm nemotronh |
| `NS_NH_MMVQ` | per card | Experiment: the decode products' shape as R,KS (rows a warp group, warps splitting K: one of 1,1 1,4 2,1 2,2 2,4 4,1 4,2), for every matrix and row count (default: the per-card table in `nh_iq.cu`) | kernels:llm |
| `NS_NH_CPU` | 1 | 0: the CPU path for part of the pinned experts is off whatever NS_NH_CPU_FRAC says | llm nemotronh |
| `NS_NH_CPU_FRAC` | 0 | part of each layer's pinned experts multiplied by the CPU (the engine's own products, `llm/nemotronh/src/cpu/`) instead of copied to the card, 0 to 1; measured slower than the copies over gen4 x16, so off | llm nemotronh |
| `NS_NH_CPU_ISA` | the widest the CPU has | the widest vector path the CPU products may use: `scalar`, `avx2`, `avx512` (with AVX-512 each type takes whichever of its AVX2 and AVX-512 forms timed faster at start) | llm nemotronh |
| `NS_NH_CPU_THREADS` | the CPUs this process may use | threads of the CPU path (NS_NH_CPU_FRAC) | llm nemotronh |
| `NS_NH_DENSE_GEMM_MIN` | 16 | rows from which a dense matrix's product goes through the tensor cores (dequantized to half, one GEMM) rather than the quantized product | llm nemotronh |
| `NS_NH_DIRECT` | 1 | 0: expert reads from the file through the page cache instead of O_DIRECT | llm nemotronh |
| `NS_NH_DYN_VRAM` | 0 | 1: decode's copies up go into the VRAM tier's slots (LRU) instead of a per-pass buffer (measured slower: off) | llm nemotronh |
| `NS_NH_GEMM_MIN` | 12 | rows of one expert from which its product goes through the tensor cores rather than the quantized product | llm nemotronh |
| `NS_NH_HOT` | 1 | 0: the expert profile (expert-profile.txt) is not used to fill VRAM and the pinned cache at load | llm nemotronh |
| `NS_NH_IO_THREADS` | 24 | threads reading experts from the file (many reads in flight: an NVMe's speed) | llm nemotronh |
| `NS_NH_KL` | off | nh --bench: FILE - the first run writes each decode step's top 256 log-probabilities and token there; later runs feed its tokens and print KL and top-1 agreement | llm nemotronh |
| `NS_NH_OVERLAP` | 1 | 0: decode multiplies a layer's experts only after every missing one is read (on: the ones it has while the misses are read) | llm nemotronh |
| `NS_NH_PINNED_GIB` | 14 (the card sets 22) | GiB of pinned host memory for the expert cache: the biggest speed knob (--opt-pinned-gib) | llm nemotronh |
| `NS_NH_PREDICT` | 1 | 0: the next MoE layer's routing is not guessed from the residual stream (no reads ahead of the router) | llm nemotronh |
| `NS_NH_PRED_AHEAD` | 1 | MoE layers guessed ahead (further guesses read wrong experts that push right ones out: measured slower) | llm nemotronh |
| `NS_NH_PRED_K` | 22 | the top experts of a guess whose misses are read ahead | llm nemotronh |
| `NS_NH_PRELOAD` | 1 | nh: 0 skips filling VRAM and the pinned cache from the expert profile at start | llm nemotronh |
| `NS_NH_PRE_K` | 8 | copies toward VRAM for only the first this many of a guess's experts (by score): a wrong guess's copy costs the link's time | llm nemotronh |
| `NS_ERGO_DENSE` | file | The dense matrices' types on the card, made by the GPU at every load: `file` (as stored; what does not fit VRAM is read over PCIe), `q4k`, `q5k`, or a list where the last word found in a matrix's name decides: `q4k,attn_output=q5k,output=file` (--opt-dense). The routed experts are never changed | llm ergo |
| `NS_ERGO_AHEAD` | 1 | Layers ahead (up to 3) whose routers are run on this layer's rows, the experts they name read from the file early; the output never depends on it (--opt-ahead) | llm ergo |
| `NS_ERGO_GROUP` | 2048 | Rows of a prompt each layer goes over before the next layer starts: an expert is read and copied once for all of them; a row takes ~110 KB of VRAM (--opt-group) | llm ergo |
| `NS_ERGO_FIXED_SUM` | | 1: a prompt pass sums its routed experts in 64-bit fixed point, so that it repeats bit for bit whatever order the store hands them over in (measurements: two runs then differ only by what they change); 16 MiB more VRAM a 2048-row group | llm ergo |
| `NS_ERGO_HOST_SMALL` | 0 | 1: a dense matrix that finds no room in VRAM (a long context's caches took it) is still made as NS_ERGO_DENSE says, in pinned memory, half the bytes over PCIe a token; 0: kept as the file has it (Q8_0) (--opt-host-small) | llm ergo |
| `NS_ERGO_KV_DRAFT` | NS_ERGO_KV's | The DSpark drafter's cache form (the same names): it changes how many drafts are taken, never the text (--opt-kv-draft) | llm ergo |
| `NS_ERGO_KSTATS` | | set: a conversation's first pass prints, for each global layer, how much of its keys' and values' mean square is their mean over the rows, and the last row's logit spread (what the cache forms are designed by); set to a directory: also writes the pass's queries, keys and values there as f32 (l{layer}.q, .k, .v) | llm ergo |
| `NS_ERGO_KV` | f16 | The global layers' and the drafter's key / value cache: `f16`; `q8` (q8_0, 136 bytes a head's row against 256); `turbo4` / `turbo3` (a fixed random Walsh-Hadamard rotation, then 4 / 3-bit Lloyd-Max values and a norm, 68 / 52 bytes); `k8v4` (keys q8, values turbo4). The sliding layers' rings stay f16. Changes the output: measured in docs/ports/ergo.md (--opt-kv) | llm ergo |
| `NS_ERGO_SERIAL` | | 1: the CPU's experts wait for the GPU's shared expert, to measure what doing both at once gives | llm ergo |
| `NS_ERGO_IMATRIX` | ergo-imatrix.gguf beside the model | The importance matrix the errors of `NS_ERGO_DENSE` are weighted by; without one they are unweighted (--opt-imatrix) | llm ergo |
| `NS_ERGO_EXPERTS` | store | `file`: every routed expert copied to the GPU from the mapped file: slow, what the store and the CPU's products are checked against (--opt-experts) | llm ergo |
| `NS_ERGO_PINNED` | 1 | The experts' RAM is page-locked, at most 70.6 % of the machine's: copies to the card run at the link's speed. It cannot be swapped out: 26 GiB stay free beside it (with 10 the machine stalled). 0: ordinary memory, at most 60 % (88 of 125 GiB of it stalled the machine) (--opt-pinned) | llm ergo |
| `NS_ERGO_PROFILE` | none | file of the routing counts of earlier runs, read at the start (the hottest experts go to VRAM, the next to RAM) and written when the engine goes (--opt-profile) | llm ergo |
| `NS_ERGO_RAM_GIB` | what is available but 26 | GiB of RAM for experts, page-locked at most 70 % of the machine's whatever is asked for (--opt-ram-gib) | llm ergo |
| `NS_ERGO_SPLIT` | 0 | 1: in short passes a part of the experts in RAM crosses to the card while the CPU multiplies the rest, by timings made at load (`NS_ERGO_KEEP` goes with it). The step gets 20 % shorter without the waits for the drive, about 3 % with them: within the noise, so it is off (--opt-split) | llm ergo |
| `NS_ERGO_KEEP` | 1 | With `NS_ERGO_SPLIT=1`: an expert that crosses to the card takes the place of a colder one in VRAM, where later tokens find it; 0: VRAM holds the profile's hottest for good (--opt-keep) | llm ergo |
| `NS_ERGO_THREADS` | the physical cores | CPU threads for the experts in RAM (--opt-threads) | llm ergo |
| `NS_ERGO_TRACE` | none | File the routing is written to as it happens: u16 little-endian (layer, n, n expert ids), for the store's simulator | llm ergo |
| `NS_ERGO_DRAFTER` | Ergo-dspark-Q8_0.gguf beside the model | The DSpark drafter's GGUF; `none`: no drafts (--opt-drafter) | llm ergo |
| `NS_ERGO_DRAFTER_DENSE` | q4k | The drafter's matrices' types on the card, as `NS_ERGO_DENSE`: they change how often it is right, never the text (--opt-drafter-dense) | llm ergo |
| `NS_ERGO_DRAFT_MAX` | 7 | Drafts a verify pass takes at most; 0: none (--opt-draft-max) | llm ergo |
| `NS_ERGO_DRAFT_FLOOR` | 0.6 | A draft is verified while the drafter's chance of reaching it and it being right is at least this (--opt-draft-floor) | llm ergo |
| `NS_ERGO_CPU` | | `plain`: the CPU's products without AVX-512, to check it | llm ergo |
| `NS_ERGO_RESERVE_MIB` | 400 | MiB of VRAM kept free beside the weights and caches (--opt-reserve-mib) | llm ergo |
| `ERGO_LIST` | none | Reference (`reference/ergo`): the texts `ergo-ref` runs: lines of name, prompt file, tokens to generate, level | llm ergo (check) |
| `ERGO_OUT` | none | Reference (`reference/ergo`): the directory of its dumps, one a text | llm ergo (check) |
| `ERGO_STRINGS` | none | Reference (`reference/ergo`): a JSON list of strings whose token ids it writes to tokenizer.json | llm ergo (check) |
| `ERGO_AHEAD` | unset | Reference (`reference/ergo`): set: it writes what the next layers' routers say on each layer's rows | llm ergo (check) |
| `ERGO_DRAFT` | none | Reference (`reference/ergo`): the drafter's GGUF: it drafts at every position of a text | llm ergo (check) |
| `ERGO_DRAFT_DEBUG` | unset | Reference (`reference/ergo`): that many first passes: the drafter's largest values and NaNs | llm ergo (check) |
| `ERGO_MODELS` | ~/models/nextcuda/ergo | Reference (`reference/ergo`): `run.sh`: the directory of the models | llm ergo (check) |
| `MODEL` | Ergo-E100-IQ1_S-00001-of-00003.gguf | Reference (`reference/ergo`): `run.sh`: the first shard | llm ergo (check) |
| `DRAFTER` | Ergo-dspark-Q8_0.gguf | Reference (`reference/ergo`): `run.sh` with DRAFT=1: the drafter's file | llm ergo (check) |
| `DRAFT_DEBUG` | unset | Reference (`reference/ergo`): `run.sh`: passed on as `ERGO_DRAFT_DEBUG` | llm ergo (check) |
| `NVIDIA_USERSPACE` | ~/nvdriver-assets/NVIDIA-580.178.04 | Reference (`reference/ergo`): `run.sh cuda`: the directory of the driver's libraries | llm ergo (check) |
| `ERGO_REF` | ~/models/nextcuda/ergo/ref | Reference (`reference/ergo`): `build.sh`: where the patched llama.cpp is built | llm ergo (check) |
| `ERGO_CONTAINER` | ergo-ref-PID | Reference (`reference/ergo`): `run.sh`: its container's name, so that a memory guard around it can end it | llm ergo (check) |
| `NS_NH_RESERVE_MIB` | 700 (300 over several GPUs) | MiB of VRAM kept free beside the weights (--opt-reserve-mib) | llm nemotronh |
| `NS_NH_RESIDENT_ROWS` | 128 | prompt rows a pass keeps resident without borrowing (at most the chunk) | llm nemotronh |
| `NS_NH_RING` | 1 | 0: small uploads written directly, not through the pinned ring (8 MiB) without a sync each | llm nemotronh |
| `NS_NH_TAIL_SKIP` | 8 | decode drops a chosen expert ranked after the first this many whose bytes are where NS_NH_TAIL_TIER says (0: off; measured KL 0.0037) | llm nemotronh |
| `NS_NH_TAIL_TIER` | pinned | what a dropped tail expert is: pinned (in neither VRAM nor pinned memory: a disk read) or vram (not in VRAM) | llm nemotronh |
| `NS_NH_TRACE` | off | FILE: a line per MoE layer of each decode step appended there: the layer and the experts it chose (a trace for tuning the predictor) | llm nemotronh |
| `NS_NH_MULTI_GROUPS` | 1024 | Debug: the work-groups of a MoE layer's experts in one launch (the nemotronh silo) | kernels:nemotronh silo |
| `NS_PEAK_GBS` | 608 | Debug: memory bandwidth (GB/s) the NS_Q35_PROFILE tables show each kernel's share of | llm qwen35 |
| `NS_PEAK_TF16` | 183 | Debug: f16 TFLOP/s peak the NS_Q35_PROFILE tables compare the f16 GEMMs with | llm qwen35 |
| `NS_PEAK_TF32` | 22.9 | Debug: f32 TFLOP/s peak the NS_Q35_PROFILE tables compare the other kernels with | llm qwen35 |
| `NS_Q35_CHUNK` | 2048 rows when they fit beside the weights and a session, else 1024 or 512 | a prompt pass's rows (at least 16) (--opt-chunk) | llm qwen35 |
| `NS_Q35_DRAFTS` | 2 | tokens drafted a step with MTP or DSpine (at most 7; 0: none) (--opt-drafts) | llm qwen35 |
| `NS_Q35_DSPINE` | unset (MTP) | the DSpine draft's folder (config.json, model.safetensors: Tencent's `Qwen3.8-27B-DSpine-b16`), or `auto`: a `dspine/` folder beside the model; loaded in MTP's place, its layers on the head's card, fc's share of a target layer on that layer's (--opt-dspine) | llm qwen35 |
| `NS_Q35_DSPINE_Q4K` | unset (Q8_0) | `1`: the DSpine draft's decode-only matrices (q, o, gate, up, down) made Q4_K at load instead of Q8_0; fc, k and v stay Q8_0 (nextsycl docs/drafters.md, "requantize the drafter smaller"): ~0.9 GiB less on the head's card, which the plan gives to the target's layers | llm qwen35 |
| `NS_Q35_DSPINE_DUMP` | unset | Debug: a folder the DSpine draft writes its inputs and outputs into (the residual stream after its target layers each pass, each draft's rows), for `tooling/dspine-ref.py` | llm qwen35 |
| `NS_Q35_HEAD` | last | first: the head and the draft block on the first GPU (the faster card's room to layers; measured: prompts about the same, decode slower) | llm qwen35 |
| `NS_Q35_KV` | auto | the attention cache's format a card: auto - q8_0 (272 bytes a head's row) on the card the plan fills first, half (512) on the others where it fits; auto-q4 - q4_0 (144) there instead; q8, q4, f16 - that on every card | llm qwen35 |
| `NS_Q35_KV_ROT` | 0 | 1: a quantized cache rotated (a 32-value Hadamard transform a block on keys, values and queries, the output turned back: q4_0's error a third smaller) | llm qwen35 |
| `NS_Q35_PLAN_LOG` | 0 | Debug: 1 - the plan's room and need a GPU, and each GPU's free memory after each step of the load | llm qwen35 |
| `NS_Q35_GRAPHS` | 1 | 0: pipelined prompt stages and static decode/verify per-GPU stages launched kernel by kernel instead of as CUDA graphs | llm qwen35 |
| `NS_Q35_PIPE` | 1 | 0: a prompt over two GPUs a pass a chunk instead of pipelined (the first GPU on chunk k+1 beside the last on k) | llm qwen35 |
| `NS_Q35_VQ8` | 9 (never) | the rows (2..8) from which a decode / verify pass's products are q35_vq8's (each weight block decoded once, the rows on the int8 tensor cores) for IQ3_S / IQ3_XXS / IQ4_XS matrices: one number, or one a card in the engine's order | llm qwen35 |
| `NS_Q35_VQ8_CHECK` | 0 | Debug: 1 - each q35_vq8 product compared with the decode products' (the largest difference printed) | llm qwen35 |
| `NS_Q35_VQ8_TYPES` | all it has | Experiment: the block types q35_vq8 takes (names, comma-separated: `IQ3_S,IQ4_XS`) | llm qwen35 |
| `NS_Q35_VQ8_WARPS` | 8 under 2,048 rows, else 4 | Experiment: warps a block of q35_vq8 (2, 4 or 8) | kernels:qwen35 |
| `NS_Q35_VERIFY_MMQ` | 9 (never) | the rows from which a decode / verify pass's products are the prompt products' (int8 tensor cores) where it has the matrix's type, instead of the decode products': one number, or one a card in the engine's order (`9,6`: the 3060 never, the 5070 from 6 rows) | llm qwen35 |
| `NS_Q35_MMQ` | 1 | 0: a prompt chunk's products by each matrix expanded to half and cuBLAS instead of the tile products (`q35_tiles.cu`: int8 tensor cores from the blocks) | llm qwen35 |
| `NS_Q35_TILE_OPTS` | 119 | Bitmask of bit-exact tile optimizations in `q35_tiles.cu` (bit 0: wave spread, bit 1: IQ2_S shared codebook, bit 2: `v1_k` 1-row, bit 4: `mr_k` 2..32 rows, bit 5: `mr_k` F-mode, bit 6: IQ2_*/Q2_K/Q3_K on `mr_k`; 0 disables all) | kernels:qwen35 |
| `NS_Q35_VISION` | 1 | 0: no vision tower (the mmproj beside the model left unloaded: no pictures, its memory to the context) | llm qwen35 |
| `NS_Q38_CASES` | none | Test: a directory the Qwen3.8 template test writes each case's prompt to (compared with the jinja template by tooling) | tok (tests) |
| `NS_Q35_MMVQ_GROUPS` | 512 | Experiment: work-groups of the silo's matrix-vector kernels with a lookup table | kernels:qwen35 silo |
| `NS_Q35_MMVQ_ROWS` | 0 (each type's own) | Experiment: rows a sub-group (1, 2 or 4) for every 256-block type of the silo's matrix-vector kernels | kernels:qwen35 silo |
| `NS_Q35_MTP` | the first .gguf in an MTP/ folder beside the model | the MTP draft block's GGUF (--opt-mtp) | llm qwen35 |
| `NS_Q35_PROFILE` | off | Debug: 1 times every kernel on the device with its bytes and arithmetic (needs NS_PROFILE=gpu; one GPU only) | llm qwen35 |

### qwen35loop

Looped Qwen3.8-27B (`llm/qwen35loop`, its silo `kernels/llm/qwen35loop/silo`; docs/ports/looped-qwen.md): the qwen35 core with its
layers 24-39 run T times and the release's loop adapter. The qwen35 settings above (NS_Q35_KV, NS_Q35_CHUNK, NS_Q35_DRAFTS, NS_SPLIT ...)
apply to it as well.

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NS_LLM_ARCH` | the file's architecture | the llm engine that serves the model whatever its GGUF's `general.architecture` (qwen35_loop: a qwen35 file run looped; the card sets it) | llm (every engine's choice: nextcuda_llm::kind_for) |
| `NS_QL_ADAPTER` | none (the load fails) | the loop adapter's safetensors (Looped-Qwen3.8-27B's `ckpt_*.safetensors`; its `ckpt_*.json` beside it gives the loop's layers, LoRA alpha and trained slots) (--opt-adapter) | llm qwen35loop |
| `NS_QL_PASSES` | 3 | the loop's passes T (1: Qwen3.8 itself, bit for bit; at most 8; each pass after the first its own caches) (--opt-passes) | llm qwen35loop |
| `NS_QL_LOOPCD` | 0.15 with 3 passes or more, else 0 | LoopCD-Hidden's omega on the last pass's output before the coda (h + omega (h - m_{T-2}), RMS-matched; 0: off) (--opt-loopcd) | llm qwen35loop |
| `NS_QL_LOOPCD_SPAN` | think | the rows LoopCD changes: think, those of `<think>` spans (the `<think>` row in, the `</think>` row out, a session's span carried across passes; the release's thinking-only LoopCD) or all, every row (--opt-loopcd-span) | llm qwen35loop |
| `NS_QL_MTP` | gguf (the model's own MTP block) | the draft block: the release's calibrated MTP head (`model-mtp.safetensors`: written once beside it as `model-mtp.nextcuda-q8_0-v1.gguf`, read from the last layer's rows before the output norm) or gguf (--opt-mtp-head) | llm qwen35loop |

### nemochonk

Mistral NemoChonk (`llm/nemochonk`, its kernels `kernels/llm/nemochonk`; the port's log: the worktree's docs/ports or the porter's notes). The dense weights on the card, the routed experts in pinned host memory.

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NS_NC_CHUNK` | 4096 | a prompt pass's rows (--opt-chunk; 16 to 8192); passes longer than NS_NC_RESIDENT_ROWS borrow their arena from the expert cache's tail | llm nemochonk |
| `NS_NC_RESIDENT_ROWS` | 256 | the rows the arena's own buffer holds (decode, short prompts) | llm nemochonk |
| `NS_NC_PREFETCH_ROWS` | 256 | a pass of at least these rows uploads the next MoE layer's experts while the current layer runs (the first MoE layers that fit stay on the card from pass to pass) | llm nemochonk |
| `NS_NC_PROMPT_MOE` | 64 | a pass of at least these rows multiplies its routed experts with the silo's grouped products on the tensor cores (half activations); 0 keeps the int8 products | llm nemochonk |
| `NS_NC_ATT_GEMM` | on | 0: a prompt pass's attention and indexer with the plain kernels instead of products (half in, float32 sums) | llm nemochonk |
| `NS_NC_COPY_BATCH` | on | 0: the experts' uploads one copy at a time instead of one ns_stream_copy_batch a layer | llm nemochonk |
| `NS_NC_RESERVE_MIB` | 600 | VRAM left free when the load plans the largest context (--opt-reserve-mib) | llm nemochonk |
| `NS_NC_CACHE_MIB` | what is free less the context and the reserve | VRAM for routed experts (slots of an expert's up and down blocks, least recently used out) (--opt-cache-mib) | llm nemochonk |
| `NS_NC_CACHE_CTX` | 32768 (or the sessions asked for) | the context the default expert cache leaves room for (--opt-cache-ctx) | llm nemochonk |
| `NS_NC_CPU` | 8 with AVX-512 VNNI, else 0 | decode: the experts not on the card multiplied by this many host threads (AVX-512 VNNI, the same bits as the card's) instead of uploaded and waited for (--opt-cpu; 0: uploaded) | llm nemochonk |
| `NS_NC_CPU_UPLOAD` | 0 with NS_NC_MTP, else 2 | with NS_NC_CPU: how many of a layer's host experts are also uploaded to the cache for later passes (not waited for; the uploads slow the card's own work; with drafts the verify passes' split uploads keep the cache fresh) | llm nemochonk |
| `NS_NC_POOL_SPIN` | 200 | with NS_NC_CPU: microseconds the host threads spin after a run before they sleep | llm nemochonk |
| `NS_NC_CPU_GROUP` | off | with NS_NC_CPU: 1 has the host's entries that share an expert done by the same parts (weights read once; measured no faster) | llm nemochonk |
| `NS_NC_IQ2` | off | with NS_NC_CPU: FILE, the same model's IQ2_XXS GGUF (aimlapi's): the host's expert products from its experts (IQ2_XXS ups, IQ2_XXS / Q2_K downs, pinned, +23 GB) - changes the outputs (kl text, cold cache: KL 0.116, top-1 85.7 %, ppl 11.89 vs 10.94; long text, warm: KL 0.042, top-1 91.7 %, ppl 10.57 vs 10.08) | llm nemochonk |
| `NS_NC_IQ2_CPU` | vector | with NS_NC_IQ2: plain = the scalar products (a check of the vector ones) | llm nemochonk |
| `NS_NC_ROUTER` | float | f16: decode's routers from half copies (+88 MiB) - changes the outputs (KL 0.0039, top-1 97.4 % vs the float router; speed within 1 %) | llm nemochonk |
| `NS_NC_Q3K_TILES` | 0 | 1: Q3_K matrices of a prompt or verify pass through the int8 tile products instead of the half expansion - changes the outputs (KL 0.053, top-1 90.8 % on an A5000; no clear speed gain) | llm nemochonk |
| `NS_NC_CPU_WAKE` | 1 | with NS_NC_CPU: the host threads woken before each MoE layer's picks are awaited (0: woken by the run) | llm nemochonk |
| `NS_NC_FUSE` | on | 0: decode's products of one input one at a time (on: q with k, gate with alpha and beta, k with the indexer's k - grouped by the product's shape, the same bits) | llm nemochonk |
| `NS_NC_PREDICT` | 0 | decode: the next MoE layer's router on this layer's input, its top N picks' experts uploaded ahead (measured slower at 10: off) | llm nemochonk |
| `NS_NC_PREDICT_UP` | 8 | with NS_NC_PREDICT and NS_NC_CPU: the most predicted misses of the next MoE layer uploaded a layer (with NS_NC_TIMES: the prediction accuracy printed; measured slower: the uploads hold up the card) | llm nemochonk |
| `NS_NC_MTP` | unset | the MTP block's side file (nemochonk-mtp.gguf, blk.40: 85 MiB on the card, 1.5 GiB of experts pinned, its experts in the expert cache as one more layer); with it decode steps draft and verify (exact: the same ids) | llm nemochonk |
| `NS_NC_MTP_DRAFTS` | 1 | with NS_NC_MTP: drafts a decode step (one verify pass of 1 + them; 2 and 3 measured slower); with NS_NC_MTP_TAU the most | llm nemochonk |
| `NS_NC_MTP_TAU` | 0 | with NS_NC_MTP: drafts kept while the running product of their probabilities (over the head's rows read) stays at least this (0: always NS_NC_MTP_DRAFTS); 3 at 0.3-0.85 and 2 at 0.8 measured within 2 % of 1 draft | llm nemochonk |
| `NS_NC_MTP_VOCAB` | 65536 | with NS_NC_MTP: the drafts' head reads the vocabulary's first rows only (a draft past them is turned down by the verify pass) | llm nemochonk |
| `NS_NC_MTP_MEASURE` | 0 | Debug, with NS_NC_MTP and NS_NC_TIMES: no drafting; the block's next N drafts made after each decode pass and their hit rate per depth printed | llm nemochonk |
| `NS_NC_SPLIT` | 250,120 | PCIE_US,HOST_US (0: off): a verify pass's misses of a layer split - some uploaded and multiplied on the card in the same pass while the host does the rest, as many as finish soonest by these costs an expert (one-token passes: measured no gain, not split) | llm nemochonk |
| `NS_NC_DFLASH` | unset | the DFlash2 drafter's directory (TensorFold/NemoChonk-Nano-95B-A7B-DFlash2: model.safetensors; 798 MiB of Q8_0 on the card, made at load): drafts a block of 15 from the trunk's readouts after blocks 0/10/19/29/39; preferred over NS_NC_MTP when both load (measured slower than MTP here) | llm nemochonk |
| `NS_NC_DRAFT` | unset | mtp: the MTP block drafts when both it and DFlash2 are loaded | llm nemochonk |
| `NS_NC_DF_TAU` | 0.3 | with NS_NC_DFLASH: drafts kept while the running product of their probabilities stays at least this (0: all NS_NC_DF_MAX) | llm nemochonk |
| `NS_NC_DF_MAX` | 4 | with NS_NC_DFLASH: drafts a step at most (1..7) | llm nemochonk |
| `NS_NC_DF_TAP` | norm | with NS_NC_DFLASH: the trunk readout fed to it - norm (the head's stream read and norm), head (the head's read), mean (the streams' mean); measured alike | llm nemochonk |
| `NS_NC_DF_SEL` | 1 | with NS_NC_DFLASH: 0 picks each position's best logit instead of the candidate selector's walk | llm nemochonk |
| `NS_NC_DF_NOCTX` | 0 | Debug, with NS_NC_DFLASH: 1 drafts without the context rows (a check of the injection) | llm nemochonk |
| `NS_NC_TRACE` | off | Debug: a file each MoE layer's picks are written to, a line a layer of a pass | llm nemochonk |
| `NS_NC_VISION` | unset | the vision projector (AtomicChat's `mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf`, pixtral): pictures in prompts (`[IMG]`; OpenAI image_url, Anthropic image, a message's images). A bare name: beside the model | llm nemochonk |
| `NS_NC_VISION_IDLE_S` | 300 | seconds the vision tower's weights stay in host memory after a picture (0: read for each picture) | llm nemochonk |
| `NS_NC_VISION_DUMP` | unset | PREFIX: each picture's patches, ViT output, merger input and rows written as raw float32 (a check against reference/nemochonk/nc-vis-ref.cpp) | llm nemochonk |
| `NS_NC_KV_VRAM` | 32768 | a session's own attention rows on the card (and what the load leaves room for); a longer context's keys, values and indexer keys go to pinned host memory, read through a mirror in the expert cache's last slots (every indexer key, a ring of the latest keys and values) that grows with the context in use - the same answers as rows on the card | llm nemochonk |
| `NS_NC_KV_RING` | 65536 | a long context's decode: the ring's rows (latest keys and values on the card; selected rows older than it gathered from the host's) | llm nemochonk |
| `NS_NC_KV_RING_MAX` | as the cache can spare | a long context's prompt pass: the ring's rows at most (512 at least, and a pass's rows: a check of the host's rows) | llm nemochonk |
| `NS_NC_KV_LOG` | off | 1: a line each time a long context's mirror is built or resized | llm nemochonk |
| `NS_NC_SPARSE_AT` | 32768 | a prompt pass's attention past this many keys over each row's selected keys alone (a block a row, all heads), not the products over every key | llm nemochonk |
| `NS_NC_TOPK_BIG` | 32768 | a decode step's indexer top-k over more keys than this with a row's work over many blocks (three radix passes, then each block's share in place order: the same places as the one-block kernel) | llm nemochonk |
| `NS_NC_TIMES` | off | 1: every 64 decode passes, their wall time split without draining the stream: the host waiting for the card (picks, logits), the host's expert products, the host's other time | llm nemochonk |
| `NS_NC_ROUTE_TRACE` | unset | FILE: appended, a 32-byte record a routed row of each MoE layer (u32 pass, u32 position, u8 layer, u8 flags: bit 0 decode, bit 1 the pass's first row; u16 mask of picks already on the card; u16 x 10 picks) | llm nemochonk |
| `NS_NC_PROFILE` | off | Debug: 1 drains the stream at each phase of a pass and prints the phases' wall time every 64 passes; gpu (with NS_PROFILE=gpu) times the card between the phases from events instead, no drains, with the host's time beside each | llm nemochonk |
| `NS_NC_GAPS` | off | Debug (needs NS_PROFILE=gpu): 1 times the card in each decode segment (pass start or a MoE layer's experts issued, to the next picks), the MoE tails and picks-to-experts spans; 2 also holds the card at each segment's start until the host has issued all of it (the card's time with every launch queued) | llm nemochonk |

### museglimmer

Meta's Muse Glimmer (`llm/museglimmer`, its kernels `kernels/llm/museglimmer`; the port's log: docs/ports/museglimmer.md). One card, the weights resident; the DFlash2 drafter beside the model.

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NS_MG_CHUNK` | 512 | a prompt pass's rows (--opt-chunk; 32 to the window, 2048) | llm museglimmer |
| `NS_MG_DRAFT` | a dflash-*.gguf beside the model | the DFlash2 drafter's file (--opt-draft; none: no drafter) | llm museglimmer |
| `NS_MG_DRAFTS` | 15 (7 with NS_MG_TREE=0) | tokens drafted a step, at most the drafter's block less one (--opt-drafts; 0: no drafter): the tree's deepest chain. With the tree and the faster drafter attention (A5000 laptop card, 256 tokens, greedy / t1): JSON 78.5 -> 99.7 / 81.6 -> 103.1 tok/s at 15 vs 7, edit +2%, code and prose the same; a chain verifies all its drafts, and keeps its old 7 (t0, 7 vs 15: code 39.1 vs 35.7, prose 30.8 vs 27.4, JSON 76.7 vs 87.2, edit 87.8 vs 126.1) | llm museglimmer |
| `NS_MG_RESERVE_MIB` | 300 | VRAM left free when the load plans the largest context (--opt-reserve-mib) | llm museglimmer |
| `NS_MG_LONG` | auto | contexts past the card (to the model's 1M tokens; docs/ports/museglimmer.md "Contexts past the card"): the full layers' caches grow with the session, and when the card runs out of room layers' matrices move to pinned host memory and stream through two VRAM slots each pass (the same bits). auto: on when the sessions asked for more than the card holds beside the weights (`--ctx max` too); 1: on; 0: off (one weight slab, fixed caches: the program before 2026-12-26) | llm museglimmer |
| `NS_MG_KV_START` | 16384 | the long mode: a session's full-layer caches at the start (positions, a multiple of 8,192); they grow to the next multiple of 16,384 (less when that would stream a layer and less would not) | llm museglimmer |
| `NS_MG_LONG_CTX` | the model's | the long mode: the most tokens a session may grow to (also capped by the card's room with every layer streamed) | llm museglimmer |
| `NS_MG_LONG_RESERVE_MIB` | 128 | the long mode: VRAM kept free when the caches grow (below it a layer's matrices move to host memory; the load's plan keeps NS_MG_RESERVE_MIB, part of which the first passes take) | llm museglimmer |
| `NS_MG_LONG_STREAM` | 0 | the long mode: layers whose matrices stream from host memory from the load on (a check of the streaming path) | llm museglimmer |
| `NS_MG_TILES_FROM` | 1 with the drafter, else 17 | rows from which a product takes the tile kernels (--opt-tiles-from); 1: a 16-row verify pass costs ~1.25 one-row passes and drafted text is the same as undrafted, a plain row ~25% slower than decode's products | llm museglimmer |
| `NS_MG_TREE` | 31 | drafts verified as a tree of at most this many nodes past the committed token, at most 31 (--opt-tree): the drafter's candidates under the selector's scores and the context's echoes, grown best first; one pass, plain decoding walked down it (greedy and sampled text the same as undrafted); 0: the drafter's chain of NS_MG_DRAFTS | llm museglimmer |
| `NS_MG_PLAN` | net | who prices the tree's children (--opt-plan): net, Sneo's fitted planner (the draft's 16 logits, the echo's votes, the target's recent entropy); soft, the softmax of the selector lattice's scores and an echo estimate | llm museglimmer |
| `NS_MG_TREE_GROW` | 0.01,0.03,0.05 | the tree grows past 8, 16 and 24 rows (a pass's cost rises in steps of 8) only when the next node's estimated path probability is above these (--opt-tree-grow) | llm museglimmer |
| `NS_MG_ECHO` | 1 | 0: no echoes in the tree (--opt-echo); 1: where the last tokens appeared before in the context, the token after them offered too (an edit of a file the conversation holds) | llm museglimmer |
| `NS_MG_EMBED_HOST` | 1 | 0: the token table (0.76 GB) on the card instead of in mapped host memory (--opt-embed-host) | llm museglimmer |
| `NS_MG_STATS` | off | 1: every 64 verify steps, the drafts made and kept on stderr | llm museglimmer |
| `NS_MG_DEBUG` | off | Debug: each verify step's token, drafts and kept tokens on stderr | llm museglimmer |
| `NS_MG_PROF` | off | Debug: 1 lists a verify step's host phases (drafter, planner, pass, acceptance, keep) after the run; with `NS_PROFILE=gpu` also each pass's card time by call (drafter and target passes by rows), from stamps on the stream | llm museglimmer |
| `NS_MG_FUSE` | 1 | 0: the post norms and the next RMS norm as separate launches, the attention gate and the SwiGLU apart from the next product's input quantization, and the q and k norms apart from each other and from the cache store (the fused kernels give the same bits; a 16-row pass at 4K: those kernels 3.37 -> 2.69 ms) | llm museglimmer |
| `NS_MG_TILE_OPTS` | 119 | the tile products' scheduling for the process (`ns_q35_tiles_options`), the same bits either way: 1 the last wave's rows spread over every slot where plain tiling leaves it under 90 % full (FFN gate and up: 156 tiles on 96 slots become 96 of 128 rows and 96 of 80; ~11 % off those products), 2 IQ2_S's 8 KB codebook in shared memory up to 32 input rows (~5 % off its products), 4 one input row of the wide IQ3_S / IQ3_XXS / IQ2_S / Q4_K matrices on a warp-a-row dp4a kernel (v1_k) that keeps the tiles' arithmetic - the halves' exact integer sums, the same float steps in K order, the stream-k parts and their fixup order (FFN gate at one row 243 -> 173 us), 16 verify-size passes (2 to 32 rows) of Q4_K, IQ3_XXS and IQ3_S on mr_k - each warp copies its 16 rows' blocks a chunk ahead (cp.async) and each lane decodes only the values of its mma fragments, the piece's k order permuted alike in x (Q4_K gate at 16 rows 282 -> 202 us, the output head 3,208 -> 2,060; a 16-row pass 75.0 -> 69.5 ms), 32 mr_k with fewer instructions - each lane's copies of a chunk from pointers set once a tile (whole 16-byte units), IQ3_S's index bits put in place by one byte permute from words read once a chunk, its scales a byte permute, its signs a prmt sign mask and one xor (its codebook bytes are odd: -v is v ^ 0xfe) - the same values, sums and float steps (IQ3_S gate at 16 rows 255 -> 182 us, IQ3_XXS 269 -> 195; a 16-row pass 66.3 -> 57.5 ms), 64 IQ2_S's verify passes on mr_k too - each 16 values its own k16 product and scale, the halves' integer sums as the tiles have them (its gate at 16 rows 302-328 -> 220-238 us; FFN gate and up in a 16-row pass 23.0 -> 21.8 ms); 0 none | llm museglimmer |
| `NS_MG_QKV` | on | a verify pass's q, k, v and attention-gate products in one launch (`ns_q35_tiles_mmq4`, needs tile option 16), each matrix's thread blocks, stream-k shares or K split and their sums' order as its own launch would have them: the same bits (16-row pass: those products 10.4 -> 8.3 ms); 0 a launch each | llm museglimmer |
| `NS_MG_DF_TC` | 1 | 0: the drafter's block attention on the f32 kernel (`ns_mg_df_attn`); 1: on the tensor cores (`ns_mg_df_attn_tc`: f16 queries and weights, f32 sums). The drafts only: the text never depends on it | llm museglimmer |
| `NS_MG_DTOP` | 1 | 0: the drafter's top candidates by qwen35's `ns_q35_dsp_topk` and a pick; 1: by `ns_mg_dtop` (chunk maxima, then the chunks that reach the K-th: the same candidates in the same order, their values beside) | llm museglimmer |
| `NS_MG_PQ` | 1 | 0: the next products' input quantized in its own launch; 1: a post norm's launch (`ns_mg_post_rms_q`, with NS_MG_FUSE) also quantizes the normed rows for the tile products when the next products read layout 2: the same bytes, one launch fewer each | llm museglimmer |
| `NS_MG_TOP_DEV` | 1 | 0: a sampled tree step reads each row it walks whole (808 KB) and samples on the host; 1: each row's likeliest 256 and its entropy picked on the card (`ns_mg_top`) and the draws made from them (`sampling::dist_top` with the sampler's uniforms: the same tokens) | llm museglimmer |
| `NS_MG_GREEDY_DOUBT` | 0 | 1: greedy tree steps feed the target's entropy (of the capped logits, on the card) to the planner's doubt as sampled steps do (else it stays 0.3); measured no better (code 48.5 -> 46.8, prose 35.5 -> 35.8, JSON 79.6 -> 78.3, edit 170.5 -> 168.0 tok/s) | llm museglimmer |
| `NS_MG_FAST1` | 0 | 1 (opt-in, changes the text): one-row products on decode's kernels even with the drafter loaded (NS_MG_TILES_FROM 1): an undrafted request 15.8 -> 21.4 tok/s, but undrafted text then differs from drafted. Against the tile path, 3,000 tokens scored one row a pass: KL mean 0.050 (max 8.4), top-1 the same 95.0%, perplexity 12.378 vs 12.526, cos 0.99930 | llm museglimmer |
| `NS_MG_ATTN_TCV` | 1 | 0: decode and verify passes on `attn_mq_k` / `attn_k` (the bits before 2026-12-26); 1 (the default since 2026-12-26): decode and verify passes attend on the tensor cores (`attn_tcv_k`: f16 queries and weights, f32 sums, as the prompt's `attn_tc_k`; a warp a row, a tree's own keys in a shared slab) - other rounding than `attn_k`, but a row's bits stay the same whatever rows share its pass, so drafted text still equals undrafted; 4 / 8 / 16: rows a block forced (1: 8). A5000 laptop, a layer's attention, 16 / 32 tree rows: at 4K keys 309 -> 66 / 452 -> 127 us, at 16K 851 -> 203 / 1,536 -> 393 (the default's `attn_mq_k` before the arrow). Scored against the default over 256 tokens a prompt, 16 rows a pass: KL 0.0015-0.0036, top-1 96.9-99.6%, perplexity +0.1-0.8% (1.5K, 4K, 16K; code and prose) | llm museglimmer |
| `NS_MG_ATTN_QG` | 0 | blocks that share a key head's queries in a decode pass's attention (every QG-th query each; the same bits at any value); 0: 4 or 2 when the pass has few blocks and no mask (a row at a short context 2.46 -> 1.49 ms a pass, at 4K 5.11 -> 3.54), else 1 | llm museglimmer |
| `NS_MG_ATTN_MQ` | 1 | verify passes (2..32 rows) attend with `attn_mq_k`, the same bits as `attn_k`: a tile's keys and values staged once for up to four rows and each element converted once a warp (a tree's own keys staged with the tile at their positions: each row's path node's dot taken from the lane that holds it, its value from the tile; from the cache only for a node past the tile - a 16-row tree pass's attention at a short context 4.33 -> 3.52 ms, 24 rows 5.34 -> 4.16); 0: `attn_k`; 82 / 84 / 88 / 162 / 164: warps x queries a warp forced (1 picks 164 where its waves of blocks, one an SM, take less time than 82's, two an SM, a block of 164 counted 1.9 of 82's; 82 in a window: a 16-row pass at 4K keys 289 -> 245 us, in a 2K window 149 -> 140). A5000 laptop, a tree pass's attention a layer, 16 / 32 rows: at 4K keys 460 -> 309 / 842 -> 452 us, at 16K 1,706 -> 851 / 3,346 -> 1,536; tree+echo code after a 4K prompt 43.4 -> 47.1 tok/s, after 16K 35.5 -> 41.6 | llm museglimmer |
| `NS_MG_ATTN_TC` | 1 | 0: prompt passes (more than 32 rows) attend with the f32 kernel as decode does; 1: the tensor-core kernel (f16 queries and weights, after Sneo's museLook): prefill at 6K 527 -> 713 tok/s, the logits within the old path's own rounding (KL 0.006 vs 0.009 between its 16- and 512-row passes); decode and verify unchanged | llm museglimmer |
| `NS_MG_Q5_TILES` | 1 | 0: prompt passes run the Q5_K matrices (four layers' attention) on the row products, 8 rows a launch; 1: qwen35's tile products for Q5_K (`ns_q35_tiles_mmq_q5k`): prefill at 6K 713 -> 779 tok/s; decode and verify keep the row products | llm museglimmer |

### inkling2

Inkling-2-Mini (`llm/inkling2`, its silo `kernels/llm/inkling2/silo`; docs/ports/inkling2.md).

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NS_INK2_CHUNK` | 2048 rows when they fit beside the weights and a session, else 1024 or 512 | a prompt pass's rows (more than 16) (--opt-chunk) | llm inkling2 |
| `NS_INK2_FUSED` | on (with the silo) | Experiment: 0 runs decode rows through the silo's products only, each small step its own launch as for a prompt (A/B of the fused decode steps) | llm inkling2 |
| `NS_INK2_STATIC_GRAPH` | on (with the silo) | 0: disable static per-segment CUDA decode graphs (replayed via `ns_graph_launch` with device-side position `pos_dev`) | llm inkling2 |
| `NS_INK2_PROFILE` | off | Debug: 1 times every kernel (the stream drained before and after each) and lists them after the run; gpu (with NS_PROFILE=gpu) its device time from timestamps, no drains | llm inkling2 |
| `NS_INK2_DEQ_REF` | unset | Debug: a directory of ggml's dequantized rows (`reference/inkling2/deq-ref.cpp`, `<tensor>.f32`): `llm kernels` checks the expansions against them bit for bit | llm inkling2 |
| `NS_INK2_DRAFT` | the smallest `dspark-*.gguf` beside the model | the DSpark drafter's GGUF (Unsloth's `dspark-Inkling-2-Mini-Q8_0.gguf`); loaded when drafts are asked for (`--no-mtp` / LoadOptions.draft off: not) | llm inkling2 |
| `NS_INK2_DRAFTS` | 5 | tokens drafted a step (at most the drafter's block less one: 7; 0: no drafter) | llm inkling2 |
| `NS_INK2_DRAFT_PMIN` | 0.8 | a draft (and those after it) dropped when the drafter gives it less than this probability (fewer rows to verify) | llm inkling2 |
| `NS_INK2_DRAFT_LAZY` | on | `0`: off. A one-row pass's drafter features wait and its caches are fed them in one batch before the next draft (or once 64 wait, or before a save or a copy): while the drafter rests its k / v products run once over the batch instead of once a token (nextsycl docs/drafters.md, "feed its caches lazily") | llm inkling2 |
| `NS_INK2_DRAFT_REST` | 8 | the longest rest of the drafter: after a step whose drafts bought nothing (none sure enough, or the first rejected) it skips 1 step, then 2, 4 ... up to this while that goes on; an accepted draft ends it (0: the drafter every step) | llm inkling2 |
| `NS_INK2_EXPERT_UNION` | on | 0: a decode pass of several rows (a verify) reads an expert the rows share once a row instead of once (A/B) | llm inkling2 |
| `NS_INK2_UNION` | off | Debug: 1 reads a pass's chosen experts back each layer application (a sync each) and reports the distinct experts a pass by its rows | llm inkling2 |
| `NS_INK2_PATTN` | on (with the silo) | Experiment: 0 runs a prompt pass's attention on the engine's own kernel (float32, no tensor cores) instead of the silo's flash attention (A/B) | llm inkling2 |
| `NS_INK2_PGEMM` | on (with the silo) | Experiment: 0 runs a prompt pass's routed experts an expert at a time (each expanded to half, a cuBLAS product) instead of the silo's grouped products (A/B) | llm inkling2 |
| `NS_INK2_SPLIT` | from the loop out while the faster card has the room | `A,B`: on two GPUs, the faster one's layers [A, B) (holding the loop, 6..18); the rest and the head on the other | llm inkling2 |
| `NS_INK2_PLACE` | split | `one`: the model on the last GPU given alone; when it does not fit, the routed experts of layers outside the loop (the largest stacks first) stay in pinned host memory and the experts a pass asks for are copied into LRU pools of slots on the card (--opt-place) | llm inkling2 |
| `NS_INK2_KV` | f16 | `q8`: the attention rings as q8 (a head's row 128 int8 and 4 half scales, 136 bytes against 256): ~1.9x the context in the same memory; read by the silo's attention only (--opt-kv) | llm inkling2 |

## Image

Qwen-Image 2.1 (`image/qwenimage21`).

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NS_IMAGE_OUT` | ~/.local/share/nextsycl/images | where pictures are saved | cli (image) |
| `NS_QI_*` | - | every NS_QI_ setting in nextsycl.conf is passed to the image server | cli (image serve) |
| `NS_QI_DUMP` | off | Debug: a directory: what the denoiser is given (embeds, pads, cond latents, noise) written there as raw float32 files | image qwenimage21 |
| `NS_QI_INT8` | 0 | 1: the DiT's block matrices in int8 ConvRot (~1.4x a step, half the VRAM) (--opt-int8) | image qwenimage21 |
| `NS_QI_F16ACC` | 1 | 0: the silo's products (the DiT's linears, the VAE's 3 x 3 convolutions) and attention's P V sum in float32 throughout; 1: each 32-deep slice summed in half on the tensor cores (twice their float32 rate on a GeForce), the slices in float32 | image qwenimage21 |
| `NS_QI_QK16` | 0 | 1: the silo attention's Q K^T in half sums too (a 32-feature slice at a time: 4-6x the scores' rounding, about 5 % a step at 2048 x 2048; on the 3060 it moved a picture's fine texture, so it is off) | image qwenimage21 |
| `NS_MOSS_INT8` | 1 | 0: MOSS-Image's block matrices as stored (Q8_0, about twice as long a step) instead of int8 ConvRot rows; LoRAs need the int8 ones | image mossimage |
| `NS_MOSS_ATTN` | half | the silo's attention: half (scores accumulated in half), float, fp8 or fp8v (sm_89 and up, the 5070's silo; no faster there and less exact) | image mossimage |
| `NS_MOSS_ATTN_WARPS` | the silo's own | warps a block for the silo's attention (a tuning A/B) | image mossimage |
| `NS_MOSS_FUSED` | 1 | 0: the int8 products' nsd epilogue then the step's own kernels instead of the silo's fused epilogues | image mossimage |
| `NS_MOSS_STEPS` | 50, or 4 with a turbo LoRA | the default step count (a turbo entry's card sets 8 for an 8-step distillation), 1 to 200 | image mossimage |
| `NC_PH3_RESERVE_GIB` | 2 (1.5 with a turbo LoRA) | P-H3-Image: the room (GiB, 0.5 to 8) each card keeps beside the denoiser's blocks for a picture's buffers; the blocks split over the cards around it | image ph3image |
| `NS_QI_PROFILE` | off | Debug: set: a GPU wait after each named step, the totals printed (slower; shows where the time goes) | image qwenimage21 |
| `NC_TE_HOST_CACHE` | 1 | 0: do not keep the streamed text-encoder layers in host RAM (they are re-read from disk for every prompt; saves ~5 GB of RAM). Kept, they are pinned: a layer copied to the card while the one before runs | image qwenimage21 |
| `NS_QI_SIGMAS` | the model's own schedule | a few-step preset: noise levels from 1 down, comma separated (their count is the steps) (--opt-sigmas; per request too) | image qwenimage21 |
| `NS_QI_SIGMA_SHIFT` | dynamic | dynamic: the picture size's shift on the NS_QI_SIGMAS levels; none: as given (--opt-sigma-shift; per request too) | image qwenimage21 |
| `NS_HI_*` | - | every NS_HI_ setting in nextcuda.conf is passed to the image server | cli (image serve) |
| `NS_HI_GUIDANCE` | apg | the HunyuanImage base model's guidance: apg (the pipeline's MIX_mode_0: CFG through step 5, or 38 when the negative quotes text, then adaptive projected guidance) or cfg (plain CFG every step) (--opt-guidance; per request too) | image hunyuanimage21 |
| `NS_HI_PROFILE` | off | Debug: set: a GPU wait after each named step of the DiT, the totals printed after the picture (slower; shows where the time goes) | image hunyuanimage21 |
| `NS_UP_DUMP` | unset | Debug: a directory: the upscalers write each layer's output there as raw halves (its blob, layer and shape in the name), and the tile's input - for comparing with a reference layer by layer | image upscale |

## Video

The video daemon and the studio (`nextsycl video`) and the H3 engine (`video/h3`, its core `crates/h3`, which P-H3-Image's
image engine shares).

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `H3_*` | - | every H3_ setting in nextsycl.conf is passed to the video daemon's container (and set before the GPU opens) | cli (video serve), video |
| `H3_STALL_S` | 1200 | the studio's watchdog: a running job that writes nothing this many seconds is stopped | studio |
| `H3_PROMPT_CACHE` | ~/.cache/nextcuda/h3-prompts | nextcuda: where encoded prompts are kept (a prompt seen before skips the text encoder) | video h3 |
| `H3_TE_PIN` | 1 | 0: no pinned host copy of the text encoder between clips (two pinned layer slots instead) (--opt-te-pin) | video h3 |
| `H3_TE_PIN_LOCK` | /tmp/h3-te-pin.lock | the lock file that lets one worker a host hold the pinned text-encoder copy | video h3 |
| `H3_MOE_EXPERTS` | the card's moe-experts file | the MoE experts file (int8, cut from this very denoiser) the engine runs in blocks 15-34 (--opt-moe-experts; docs/h3-moe-experts.md) | video h3 |
| `H3_MOE_FORCE` | 0 | 1: run the experts though the file names another base than the denoiser (untested quality) (--opt-moe-force) | video h3 |
| `H3_PI_ADAPTER` | the card's pi-adapter file | a pi-H3 adapter laid over the int8 denoiser: 2 or 4 steps, the frames from the last hidden states (--opt-pi-adapter; docs/ports/pi-h3.md) | video h3 |
| `H3_PI_STEPS` | from the file's name | 2 or 4: the steps the adapter was distilled for (--opt-pi-steps) | video h3 |
| `H3_PI_TRY_STEPS` | unset | 6: an experiment of ours, not LakonLab's - 6 steps with the pi-H3 adapter distilled for 4 (--opt-pi-try-steps; docs/ports/pi-h3.md) | video h3 |
| `H3_MPEG` | 0 | 1: every generate job runs MPEG-Diffusion's two-track sampler (half resolution, then full-resolution tokens on the region the region head picks; crates/h3/src/mpeg.rs, docs/ports/mpeg-diffusion.md); needs the card's mpeg-maps and region-head files (--opt-mpeg) | video h3 |
| `H3_MPEG_SWITCH` | 16 | with H3_MPEG: half-resolution steps before the region joins, of the schedule's (20 by default) (--opt-mpeg-switch; job key mpeg_switch) | video h3 |
| `H3_MPEG_HR_STEPS` | 6 | with H3_MPEG: two-track steps after the switch, linear in sigma to 0 (0: the schedule's rest) (--opt-mpeg-hr-steps; mpeg_hr_steps) | video h3 |
| `H3_MPEG_ALPHA` | 0.5 | with H3_MPEG: the region's threshold m + alpha (p - m) over the smoothed head scores (higher: a smaller region) (--opt-mpeg-alpha; mpeg_alpha) | video h3 |
| `H3_MPEG_FLOOR` | none | with H3_MPEG: a clip whose 99th-percentile smoothed score is under this stays half resolution (--opt-mpeg-floor; mpeg_floor) | video h3 |
| `H3_MPEG_FEATHER` | 4 | with H3_MPEG: the paste's ramp inside the region's edge, in full-res latent pixels (--opt-mpeg-feather; mpeg_feather) | video h3 |
| `H3_BASE` | - | test only (moe.rs real_files, ignored): the denoiser checkpoint to load | h3 tests |
| `H3_EXPERTS` | - | test only (moe.rs real_files, ignored): the experts file to load beside it | h3 tests |
| `H3_BLOCKS` | all on the first card | test only (moe.rs real_files, ignored): time at most this many of the first card's blocks | h3 tests |
| `H3_MOE_RESIDENT` | as many as fit | at most N blocks' experts (0.84 GiB each) stay on the cards, the rest stream from pinned host memory (--opt-moe-resident) | video h3 |
| `H3_RESERVE_GIB` | 2 | memory kept free on each card beside the denoiser's blocks for a clip's buffers (~11k tokens; ~3 for 16k and more; with the MoE experts it comes out of their staging room) (--opt-reserve-gib) | video h3 |
| `H3_RESIDENT` | - | test only (moe.rs real_files, ignored): the experts' resident block cap | h3 tests |
| `H3_TOKENS` | 2048 | test only (moe.rs real_files, ignored): the sequence length timed | h3 tests |
| `H3_NO_EXPERTS` | - | test only (moe.rs real_files, ignored): time the blocks without their experts | h3 tests |
| `H3_THREADS` | 8 | threads reading the checkpoint at load (--opt-threads) | video h3 |
| `H3_VAE_ATTN_PER_TILE` | off | 1: the video decoder's attention a tile at a time (--opt-vae-attn-per-tile) | video h3 |
| `LTX2_DEBUG_ENC` | none | Debug: a directory of reference VAE-encoder dumps (`check --stages vae`) to compare layer by layer | video ltx2 |
| `LTX2_FAST` | 0 | 1: the registry entry's default is the distilled DiT (8 steps, no guidance); the `ltx-2.5-fast` card sets it (a request's `fast` overrides) | video ltx2 |
| `LTX2_PROFILE` | off | Debug: 1 times each part of a DiT block per card and logs the sums per pass | video ltx2 |
| `LTX2_SPLIT` | by card speed | Experiment: the DiT blocks per card, e.g. `28,20` (default: split by measured speed) | video ltx2 |
| `LTX2_TE_Q8` | 0 | Debug: 1 keeps the text encoder in Q8_0 (a check's form: it does not fit beside the DiT) | video ltx2 |
| `LTX2_THREADS` | 8 | threads quantizing the text encoder the first time (the `threads` load option) | video ltx2 |
| `NS_VIDEO_CHARACTERS` | docs/video/characters.example.json | characters for the speech tool | cli (video tools) |
| `NS_VIDEO_ENGINES` | none | the video daemon's other models, space-separated registry ids (serve: the enabled video models decide) | cli (video start), serve |
| `NS_VIDEO_GPUS` | all | the video daemon's GPUs, e.g. "0 1" (serve: the enabled video models' GPUs) | cli (video start) |
| `NS_VIDEO_GPUSTAT` | /run/gpustat.json | the GPU telemetry file the studio reads | cli (video serve), studio |
| `NS_GPU_LOCK` | /tmp/ds2run.lock | the lock file (flock) GPU work the front door does not manage holds while it runs - tests, benchmarks, builds (tooling/gpu-run.sh): while it is held no model loads (requests get the retryable 503 cards_taken, jobs wait, the video queue pauses; what is loaded still answers) - on the cards a run names in `<lock>.cards` or holds their own `<stem>.gpuN.lock`, else every card. off: none | serve, switch |
| `NS_VIDEO_GPU_LOCK` | none | a lock file shared with the card's other users (mounted, passed as --gpu-lock) | cli (video start) |
| `NS_VIDEO_IDLE` | 600 | seconds without a job before a video worker unloads and lets its card go (0: never) | cli (video start) |
| `NS_VIDEO_LISTEN` | 127.0.0.1 | the studio's address | cli (video serve) |
| `NS_VIDEO_LLM_MODES` | none | the studio's chat modes file (the language models it switches) | cli (video serve), studio |
| `NS_VIDEO_LLM_SWITCHER` | none | a model switcher URL: its chat model stops before a video load on a shared card and comes back after | cli (video start) |
| `NS_VIDEO_MODEL` | the first video model | the model jobs get unless they name one: a registry id (serve: the enabled video models decide) | cli (video start), serve |
| `NS_VIDEO_MODELS_DIR` | none | a directory mounted as /models in the video container: what clips, templates and scene files name as /models/... (upscalers, LoRAs) | cli (video start) |
| `NS_VIDEO_OUT` | ~/.local/share/nextsycl/video | where clips go | cli (video), studio |
| `NS_VIDEO_PORT` | 8095 (`video serve`); the front door assumes 8090 | the studio's port | cli (video serve), serve |
| `NS_VIDEO_SHARED_GPUS` | none | GPUs shared with the chat model: a clip there stops chat first | cli (video start) |
| `NS_VIDEO_STUDIO` | http://127.0.0.1:8095 | the studio the video tools talk to | cli (video tools) |
| `NS_VIDEO_STUDIO_DIR` | ~/.local/share/nextsycl/studio | the studio's state (queue, projects, plan.json) | cli (video serve, plan), studio |
| `NS_VIDEO_TEMPLATES` | none | prompt templates for the studio | cli (video serve), studio |

## Audio

ACE-Step 1.5 (`NS_ACE_`), MiniMax Music 3 (`NS_MM3_`), YuE2 (`NS_YUE2_`), Qwen3-TTS (`NS_Q3T_`), VoxCPM2 (`NS_VCP_`), Whisper (`NS_WH_`). A per-request option's variable is only its name: it rides in the request (`"options"`), the engine does not read the environment for it.

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NS_ACE_CHECKPOINT` | acestep-v15-turbo | the ACE-Step DiT checkpoint a model directory loads (acestep-v15-base: the base model, for lego) | audio acestep |
| `NS_ACE_DCW` | the turbo's: 1, the base's: 0 | the wavelet-domain correction of each step (DCW; as the reference: on for turbo) (--opt-dcw) | audio acestep |
| `NS_ACE_DECODE_CHUNK` | by the card | the VAE decode's window in latent frames, 128-512 (the reference's for the card's free memory: 256 from 12 GB, 128 below) (--opt-decode-chunk) | audio acestep |
| `NS_ACE_NORMALIZE` | 1 | 0: the song is not brought to a -1 dB peak (--opt-normalize) | audio acestep |
| `NS_ACE_PLANNER` | on | 0: the 5 Hz planner LM is not loaded (no `planner` requests; less VRAM) | audio acestep |
| `NS_ACE_SHIFT` | 3.0 | the schedule's shift (t' = s t / (1 + (s - 1) t)) (--opt-shift) | audio acestep |
| `NS_SFX_SHIFT` | 5.0 | MOSS-SoundEffect's flow-match shift (sigma' = s sigma / (1 + (s - 1) sigma)) (--opt-shift) | audio mosssfx |
| `NS_ACE_VAE_SAMPLE` | 1 | 0: a recording's VAE posterior taken at its mean, not sampled as the reference (--opt-vae-sample) | audio acestep |
| `NS_AUDIO_OUT` | ~/.local/share/nextsycl/audio | where songs, speech and saved voices are kept | cli (audio), serve |
| `NS_MM3_*` | - | every NS_MM3_ setting in nextsycl.conf is passed to the audio server | cli (audio serve) |
| `NS_MM3_DIT_INT8` | 0 | 1: the flow transformer's block matrices in int8 ConvRot (--opt-dit-int8) | audio minimaxmusic3 |
| `NS_MM3_FPMATH` | strict | the decoder's oneDNN convolutions' math: strict (float32), f16, bf16 or tf32 | kernels:audio (minimaxmusic3) |
| `NS_MM3_INT8` | 0 | 1: the language model and depth decoder in int8 (half the VRAM, ~1.7x the frames a second) (--opt-int8) | audio minimaxmusic3 |
| `NS_MM3_NSD_CONV` | 0 | Debug: 1: the vocoder on the shared plain-loop convolutions (exact float32, slow) instead of oneDNN's | audio minimaxmusic3 |
| `NS_Q3T_*` | - | every NS_Q3T_ setting in nextsycl.conf is passed to the audio server | cli (audio serve) |
| `NS_Q3T_GREEDY` | 0 | the per-request option greedy's name: most likely code, no repetition penalty; a request's options only, the variable itself is not read (--opt-greedy) | audio qwen3tts |
| `NS_Q3T_INT8` | 0 | 1: the talker's and code predictor's matrices in int8 (less VRAM, faster frames) (--opt-int8) | audio qwen3tts |
| `NS_Q3T_STREAMING` | clone 1, built-in and designed voices 0 | the per-request option streaming's name: the text fed a token a frame; a request's options only, the variable itself is not read (--opt-streaming) | audio qwen3tts |
| `NS_Q3T_TEMPERATURE` | 0.9 | the per-request option temperature's name: the talker's sampling temperature; a request's options only, the variable itself is not read (--opt-temperature) | audio qwen3tts |
| `NS_Q3T_TOP_K` | 50 | the per-request option top-k's name: the talker's top-k; a request's options only, the variable itself is not read (--opt-top-k) | audio qwen3tts |
| `NS_BZ2_*` | - | every NS_BZ2_ setting in nextcuda.conf is passed to the audio server | cli (audio serve) |
| `NS_BZ2_GREEDY` | 0 | the per-request option greedy's name: the most likely code, backbone and depth decoder (deterministic; may not end); a request's options only, the variable itself is not read (--opt-greedy) | audio breezetts2 |
| `NS_BZ2_TEMPERATURE` | 0.9 | the per-request option temperature's name: the sampling temperature, backbone and depth decoder; a request's options only, the variable itself is not read (--opt-temperature) | audio breezetts2 |
| `NS_BZ2_TOP_K` | 50 | the per-request option top-k's name: the sampling top-k, backbone and depth decoder; a request's options only, the variable itself is not read (--opt-top-k) | audio breezetts2 |
| `NS_VCP_*` | - | every NS_VCP_ setting in nextsycl.conf is passed to the audio server | cli (audio serve) |
| `NS_VCP_INT8` | 0 | 1: the language models' matrices in int8 (less VRAM, faster patches) (--opt-int8) | audio voxcpm2 |
| `NS_VV_INT8` | 0 | 1: the language model's matrices in int8 (less VRAM) (--opt-int8) | audio vibevoice |
| `NS_HARU_CTX` | 28672 | positions a conversation holds (7.5 a second plus the prompt: about an hour) | audio haru |
| `NS_HARU_LM` | q8_0 | the language model's weights: `q8_0` (4.5 GB) or `f16` (8.5 GB, checks); its GGUF made once beside the checkpoint | audio haru |
| `NS_HARU_GUIDANCE` | 1.5 | the audio head's guidance (1 - 2): higher keeps the voice closer to the reference | audio haru |
| `NS_HARU_TOP_K` | 25 | the text stream's top-k (0: all) | audio haru |
| `NS_HARU_EOP_BIAS` | 0 | added to the start-speaking logit: above 0 it starts speaking sooner | audio haru |
| `NS_HARU_SPEAK_FIRST` | 0 | 1: the model opens the conversation | audio haru |
| `NS_HARU_DRY` | 1 | the DRY repetition penalty on its words | audio haru |
| `NS_HARU_EXACT_X` | 1 | 0: the language model's decode products quantize each activation row to Q8_1 (faster); 1: float32 activations (ns_q35_gemv_q8f) and half ones in the prompt - the silent / speak decision moved with the rounding | audio haru |
| `NS_HARU_STEREO` | 0 | offline (a source recording): the user on the left channel, the model on the right | audio haru |
| `NS_VCP_MAX_RATIO` | 6 | the per-request option max-ratio's name: the most patches a text token (a runaway's bound); a request's options only, the variable itself is not read (--opt-max-ratio) | audio voxcpm2 |
| `NS_WH_*` | - | every NS_WH_ setting in nextcuda.conf is passed to the audio server | cli (audio serve) |
| `NS_WH_CONDITION` | 0 | 1: Whisper prompts each 30 s window with the text before it (openai's condition_on_previous_text: a steadier style, but a mistake carries on); also a request's option condition (--opt-condition) | audio whisper |
| `NS_WH_FALLBACK` | 1 | 0: a window that runs on without ending, or decodes unsure (average log-probability under -1), is kept as greedy decoding left it instead of decoded again at rising temperatures (openai's fallback); also a request's option fallback (--opt-fallback) | audio whisper |
| `NS_WH_NO_SPEECH` | 0.6 | a window is skipped as silence when <\|nospeech\|> is likelier than this and its text unsure; also a request's option no-speech (--opt-no-speech) | audio whisper |
| `NS_YUE2_ATTN` | half | the flow's attention in YuE2's silo: half (the scores accumulated in half, twice the rate on GeForce) or float | audio yue2 |
| `NS_YUE2_COT` | full | what YuE2 writes before the music: full (a melody and chords score), melody, off (--opt-cot; a request's `cot` wins) | audio yue2 |
| `NS_YUE2_INT8` | 1 | 0: the flow's (NAR path's) matrices as stored (Q8_0, dequantized a slice a product) instead of int8 ConvRot rows on the int8 tensor cores (--opt-int8) | audio yue2 |

The speech engines carried from nextsycl (Voxtral TTS, S2 Pro, Gepard, FireRedTTS3, AuK, dots.tts, Ming-3.0-tts, Libra-TTS):

| Variable | Default | What it does |
|---|---|---|
| `NS_AUK_TILES` | 1 | the VAE's decoder and encoder over windows of one fixed length, so their kernels are made once (at load) and not for every request's and recording's length (~1 s each); 0: all at once | audio auk |
| `NS_AUK_CACHE` | 8 | recordings whose audio-tower rows and VAE statistics are kept (a repeat voice skips ~1.4 s of its prompt); 0: none | audio auk |
| `NS_AUK_FUSE` | 1 | the flow's small element-wise ops in the silo's fused kernels (a gated add with the next adaptive layer norm and the product's half result read as it is; q and k's norm and rotary rotation in one launch); 0: the shared kernels (the silo's convolution stays) | audio auk |
| `NS_AUK_INT8` | 0 | the flow transformer's attention and MLP matrices in int8 ConvRot (the `auk-int8` card sets it): less video memory and faster flow steps, a quality trade (see docs/ports/auk.md) | audio auk |
| `NS_AUK_PROFILE` | 0 | Debug: 1 prints a table of seconds a part (each op drained, so slower); steps prints the stage and flow step times only | audio auk |
| `NS_AUK_REPEAT` | 1 | Debug: the one request made N times, each timed on stderr (the first pays the kernels' first use) | audio auk |
| `NS_AUK_REPEAT_VARY` | off | Debug: 1 makes each repeat a little longer with a shorter recording (the lengths a server meets) | audio auk |
| `NS_AUK_SPEED` | 1.0 | the per-request option speed's name: a length guessed from the recording's transcript (or the text alone) is divided by it - above 1, faster speech; a request's options only, the variable itself is not read (--opt-speed) | audio auk |
| `NS_AUK_SWAY` | -1 | the per-request option sway's name: the sway coefficient bending the sampling times toward the start (the release's -1; 0 an even grid); a request's options only, the variable itself is not read (--opt-sway) | audio auk |
| `NS_LIBRA_GREEDY` | 0 | the per-request option greedy's name: always the most likely code (top-k 1, no repetition penalty); a request's options only, the variable itself is not read (--opt-greedy) | audio qwen3tts (libra-tts) |
| `NS_LIBRA_TEMPERATURE` | 0.5 | the per-request option temperature's name: the first and the residual codes' temperature; a request's options only (--opt-temperature) | audio qwen3tts (libra-tts) |
| `NS_LIBRA_TOP_K` | 50 | the per-request option top-k's name: the first code's top-k; a request's options only (--opt-top-k) | audio qwen3tts (libra-tts) |
| `NS_LIBRA_PACE` | - | the per-request option pace's name: slow / fast, with a style (instructions); a request's options only (--opt-pace) | audio qwen3tts (libra-tts) |
| `NS_MING3_TASK` | - | the per-request option task's name: tts, design, freeform, ip, basic, emotion or dialect (by default from what the request carries); a request's options only (--opt-task) | audio ming3 |
| `NS_MING3_EMOTION` | - | the per-request option emotion's name: 高兴 / 悲伤 / 愤怒 / 恐惧 / 厌恶 / 惊讶 / 中性; a request's options only (--opt-emotion) | audio ming3 |
| `NS_MING3_SPEED` | - | the per-request option speed's name: 慢速 / 中速 / 快速 (with pitch and volume); a request's options only (--opt-speed) | audio ming3 |
| `NS_MING3_PITCH` | - | the per-request option pitch's name: 低 / 中 / 高; a request's options only (--opt-pitch) | audio ming3 |
| `NS_MING3_VOLUME` | - | the per-request option volume's name: 低 / 中 / 高; a request's options only (--opt-volume) | audio ming3 |
| `NS_MING3_DIALECT` | - | the per-request option dialect's name: cantonese or chuanyu dialect; a request's options only (--opt-dialect) | audio ming3 |
| `NS_MING3_SPLIT` | 24 | the per-request option split's name: the text is cut into fragments of about this many words or characters, each made on its own; a request's options only (--opt-split) | audio ming3 |
| `NS_MING3_TRIM` | 1 | the per-request option trim's name: 0 keeps the silence the model leaves after each fragment (1 cuts it to 0.3 s, as the reference); a request's options only (--opt-trim) | audio ming3 |
| `NS_MG3_FAST` | 1 | 0: the engine's own per-launch step instead of the silo's fused one (the silo's ops unused; a check of the silo's) | audio ming3 |
| `NS_MG3_GRAPH` | 1 | 0: the silo's kernels launched one by one instead of replayed as command graphs | audio ming3 |
| `NS_MG3_PROFILE` | 0 | 1: time each kernel of a frame (and of the prompt's layers), printed at the end; the frame runs ungraphed with a sync after each kernel | audio ming3 |
| `NS_MG3_XMX` | 0 | 1: the flow transformer's and aggregator's products on the matrix engines (DPAS) with half activations - an opt-in precision change (docs/ports/ming3-tts.md "Round 2"); needs the silo | audio ming3 |
| `NS_MG3_INT8` | 0 | 1: the flow transformer's weights as per-row int8 (the matrix-engine product reads them; the half copies are dropped); the `ming3-tts-int8` card sets it; implies the matrix-engine product | audio ming3 |
| `NS_MG3_TIMES` | 0 | 1: print each fragment's set-up, first-steps and per-frame times | audio ming3 |
| `NS_LIBRA_CHECKPOINT` | - | `nextcuda audio voice enroll NAME --arch libra-tts`: the Ekam/Libra-TTS download (model.safetensors, config.json, tokenizer.json, frontend/, speech_tokenizer/) when no `--dir` / `--model` names it (else the first registered libra-tts model) | cli (audio) |
| `NS_LIBRA_CLONING` | 0 | 1: Libra-TTS clones again - a recording (ref_audio, with the optional speaker file), a saved voice's enrolled row, a recording in context. Off by default (the user's decision 2026-12-04; docs/ports/libra-tts.md): the engine refuses them and the card offers neither `clone` nor `enrolled` | audio qwen3tts (libra) |
| `NS_LIBRA_ENROL_MODE` | 0 | Libra's GPU enrolment: the products' oneMKL compute mode - 0 float32, 1 bf16x3, 2 bf16x2, 3 tf32 (faster, less exact; 0 is the one checked against enroll.py) | audio qwen3tts (libra enrol) |
| `NS_LIBRA_ENROLLED` | - | the option enrolled's name: a saved voice's enrolled voice row (`<voice>/enrolled/libra-tts.npy`, [2048] float32) spoken in the voice's place; the audio server sets it for an enrolled saved voice (--opt-enrolled FILE.npy) | audio qwen3tts (libra-tts) |
| `NS_LIBRA_IN_CONTEXT` | 1 for an enrolled saved voice, else 0 | the per-request option in-context's name: with a recording and its transcript, its codec frames ahead of the new ones, the model continuing them (method 3); a request's options only (--opt-in-context) | audio qwen3tts (libra-tts) |
| `NS_LIBRA_CLONE_SCALE` | 1.0 | the per-request option clone-scale's name: a recording's x-vector scaled by this before it takes the voice's place; a request's options only (--opt-clone-scale) | audio qwen3tts (libra-tts) |
| `NS_LIBRA_CODEC` | `<dir>/speech_tokenizer/model.safetensors` | `audio ... --dir DIR` with Libra-TTS's checkpoint: the 12 Hz speech tokenizer's model.safetensors (Qwen3-TTS's; Libra's codec.safetensors is the same decoder relaid) | audio qwen3tts (libra-tts) |
| `NS_LIBRA_SPEAKER` | - | `audio ... --dir DIR` with Libra-TTS's checkpoint: Qwen3-TTS Base's model.safetensors, whose speaker encoder clones a recording (`--ref-audio`) | audio qwen3tts (libra-tts) |
| `NS_Q3T_INT8_ROWS` | 0 | 1: int8 with a scale a row (as without the silo), not a scale every 32 weights | audio qwen3tts |
| `NS_Q3T_SPK` | card | `host` runs the speaker encoder (ECAPA-TDNN: Base's clone x-vector, and Libra's x-vector method) on the host, float32 (the reference path); else it runs on the card (the shared speaker-encoder kernels, `ns_audio_spk_*`) | audio qwen3tts |
| `NS_Q3T_PROFILE` | 0 | 1: each request's stages timed on stderr (the request, the prompt's build and prefill, the frames - with the silo the graph's recording and the time a frame; without it each stage synchronised -, the codec) | audio qwen3tts |
| `NS_Q3T_STREAM_FIRST` | 8 | a streamed answer (stream / stream_format) hands out its first sound after this many frames (8: 0.64 s of speech); then at 4x and 16x that, then at every 300-frame codec chunk end (or at once when less than 0.2 s of what was handed out is left to play) | audio qwen3tts |
| `NS_Q3T_STREAM_SCHEDULE` | - | `codec`: the streamed answer's hand-outs at the codec's bucket lengths (the older schedule, which decodes each chunk's start again at every hand-out; the A/B) | audio qwen3tts |
| `NS_Q3T_WARM_ROWS` | 128 | a model's load runs the talker's prefill once at every padded prompt length up to this many rows (0: none), so no request pays a primitive's creation (0.23 s a new length on the B65) | audio qwen3tts |
| `NS_Q3T_PAD_ROWS` | - | 0: the prompt's prefill at its exact row count (not padded to 32, 48, 64, 96, 128 ... rows; the A/B) | audio qwen3tts |
| `NS_Q3T_INT8_KEEP` | - | with int8: a comma list of what stays half (qkv, o, gu, down, head, heads, pred, first=N, last=N): `down` makes int8 closer to half at a few percent of its speed | audio qwen3tts |
| `NS_Q3T_BENCH_LONG` | a 446-character text | the long text `nextcuda audio check DIR --stages bench` times | audio qwen3tts |
| `NS_Q3T_BENCH_GREEDY` | 0 | 1: the bench stage's requests take the greedy option, so the speech repeats and the samples (printed as a hash) compare between schedules and between streamed and whole | audio qwen3tts |
| `NS_Q3T_EAGER` | 0 | 1: the silo's frame launched kernel by kernel, not replayed as a recorded graph (the A/B for the graph) | audio qwen3tts |
| `NS_S2P_BATCH` | 8 | the requests a frame takes together (the server takes that many at once); 1: one at a time (--opt-batch) | audio s2pro |
| `NS_S2P_GREEDY` | 0 | the per-request option greedy's name: the most likely code, slow and fast models (deterministic; may not end); a request's options only, the variable itself is not read (--opt-greedy) | audio s2pro |
| `NS_S2P_TEMPERATURE` | 0.7 | the per-request option temperature's name: the sampling temperature, slow and fast models; a request's options only, the variable itself is not read (--opt-temperature) | audio s2pro |
| `NS_S2P_TOP_P` | 0.7 | the per-request option top-p's name: the sampling top-p, slow and fast models; a request's options only, the variable itself is not read (--opt-top-p) | audio s2pro |
| `NS_S2P_TOP_K` | 30 | the per-request option top-k's name: the sampling top-k, slow and fast models; a request's options only, the variable itself is not read (--opt-top-k) | audio s2pro |
| `NS_FRT_STOP` | 0.5 | the per-request option stop's name: the stop head's threshold (a sentence ends when its sigmoid reaches it, after 6 patches); a request's options only, the variable itself is not read (--opt-stop) | audio fireredtts3 |
| `NS_FRT_FADE_MS` | 50 | the per-request option cross-fade-ms's name: the cross-fade joining a text's sentences; a request's options only, the variable itself is not read (--opt-cross-fade-ms) | audio fireredtts3 |
| `NS_FRT_FAST` | 1 | 0 runs the FireRedTTS3 speech engine on the shared kernels, eager (the silo's fused decode and flow head off) |
| `NS_FRT_GRAPH` | 1 | 0 runs the silo's fast path without recording the patch as two command graphs |
| `NS_FRT_CAMPP` | card | `host` runs the FireRedTTS3 speaker encoder (CAM++) on the host, float32 (the reference path); else it runs on the card (the shared speaker-encoder kernels, `ns_audio_spk_*`, in the audio library: with or without the silo) | audio fireredtts3 |
| `NS_MG3_CAMPP` | card | `host` runs the Ming-3.0-tts speaker encoder (CAM++) on the host, float32 (the reference path); else it runs on the card (the shared speaker-encoder kernels, `ns_audio_spk_*`) | audio ming3 |
| `NS_FRT_SPLIT` | 0\|1 | the per-request option split's name: 0 one generation for the whole text, else sentences of 60-80 tokens (the default); a request's options only, the variable itself is not read (--opt-split) | audio fireredtts3 |
| `NS_GP_FAST` | 1 | 0 runs the Gepard speech engine's frames on the shared kernels, a launch at a time (the silo's fused step and its graph off) | audio gepard |
| `NS_GP_GRAPH` | 1 | 0 runs the Gepard silo's fused step eager, without recording it as a command graph | audio gepard |
| `NS_GP_TEMPERATURE` | 0.3 | the per-request option temperature's name: the Gepard codebook heads' sampling temperature (0: the likeliest code of each head); a request's options only, the variable itself is not read (--opt-temperature) | audio gepard |
| `NS_GP_TOP_K` | 0 | the per-request option top-k's name: each head sampled from its k likeliest codes (0: all); a request's options only, the variable itself is not read (--opt-top-k) | audio gepard |
| `NS_GP_STOP` | 0.5 | the per-request option stop's name: the stop head's threshold (an utterance ends when its sigmoid passes it); a request's options only, the variable itself is not read (--opt-stop) | audio gepard |
| `NS_GP_REP_PENALTY` | 1.0 | the per-request option repetition-penalty's name: the logits of codes a head drew in the last 32 frames divided by it (multiplied when negative; 1 off); a request's options only, the variable itself is not read (--opt-repetition-penalty) | audio gepard |
| `NS_GP_CFG_FRAMES` | 0 | the per-request option cfg-frames's name: with guidance (`cfg` above 1: a second, text-free branch), only the first N frames guided (0: all); a request's options only, the variable itself is not read (--opt-cfg-frames) | audio gepard |
| `NS_GP_SPLIT` | 0\|1 | the per-request option split's name: 0 one utterance for the whole text, else groups of sentences of about 30 words (the default); a request's options only, the variable itself is not read (--opt-split) | audio gepard |
| `NS_GP_GAP_MS` | 120 | the per-request option gap-ms's name: the silence between a text's groups of sentences; a request's options only, the variable itself is not read (--opt-gap-ms) | audio gepard |
| `NS_GP_STREAM_FIRST` | 8 | the per-request option stream-first's name: a streamed answer's first sound after this many frames (46 ms each), decoded alone; a request's options only, the variable itself is not read (--opt-stream-first) | audio gepard |
| `NS_GP_STREAM_EVERY` | 32 | the per-request option stream-every's name: a streamed answer's sound then every this many frames (at most the decoder window less its context: 32); a request's options only (--opt-stream-every) | audio gepard |
| `NS_GP_WARM` | 1 | 0: Gepard pays its first request's costs on the first request instead of at load (the codec decoder's one window shape and the prompt buckets' work buffers, the silo's guided session, the 42 presets' speaker tokens: about 0.9 s on a B70) | audio gepard |
| `NS_DTS_EOS` | 0.8 | the per-request option eos's name: the dots.tts stop head's threshold (the patch after an LLM row whose stop probability passes it is the last); a request's options only, the variable itself is not read (--opt-eos) | audio dotstts |
| `NS_DTS_SPEAKER_SCALE` | 1.5 | the per-request option speaker-scale's name: the speaker vector's weight in the dots.tts flow head's condition; a request's options only, the variable itself is not read (--opt-speaker-scale) | audio dotstts |
| `NS_DTS_PROFILE` | 0 | 1: the dots.tts engine drains the queue after each part of a patch and prints ms a patch (flow, patch encoder, LLM, caching); 2: also the flow evaluations' parts (norms, products, q / k, attention, GELU) - slower, for measuring | audio dotstts |
| `NS_DTS_FAST` | 1 | 0 runs dots.tts on its shared kernels, a launch at a time (the silo's patch - two recorded graphs - off; also `NS_SILO=0`) | audio dotstts |
| `NS_DTS_GRAPH` | 1 | 0 runs the dots.tts silo's patch eager, without recording it as two command graphs | audio dotstts |
| `NS_DTS_SPLIT` | 1 | 0: the dots.tts LLM's prompt products 8 rows a pass (the decode's float32 product) instead of the silo's split half GEMMs (each row scaled and split in two halves, one GEMM, recombined) | audio dotstts |
| `NS_DTS_SOLVER` | euler | the dots.tts checkpoint's sampler: `euler` (flow matching: SOAR, base, the one-step checkpoint) or `scm` (the two-step sCM checkpoint); a MeanFlow checkpoint is told by its duration embedder; a load setting (the dots-tts-mf-2steps card sets it) | audio dotstts |
| `NS_DTS_TAU_MID` | 1.3 | the sCM sampler's second noise level (its checkpoint's config.json sampling.tau_mid); a load setting | audio dotstts |
| `NS_DTS_REFS` | /refs/ | `nextcuda audio check --stages frontend` (dots.tts): the directory that holds the dump's recording (request.json names it under /refs/, the reference container's mount) | audio dotstts check |
| `NS_VXT_STEPS` | 7 | the option steps's name: the flow's Euler steps a frame (upstream's 7; fewer is faster, the model is trained for 7); read from a request's options (`audio gen --opt-steps` puts it there too), the variable itself is not read | audio voxtraltts |
| `NS_VXT_ENROLLED` | - | the option enrolled's name: an enrolled voice's fitted codes (experimental; reference/voxtraltts/enroll.py) as the voice; read from a request's options (`audio gen --opt-enrolled` puts it there too), the variable itself is not read | audio voxtraltts |

## 3D

The `model3d` kind (meshes from pictures, rigging, animation) and its engines' settings, `NS_M3D_*`.

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NS_MODEL3D_OUT` | ~/.local/share/nextcuda/model3d | where meshes (GLB, with their picture and settings beside them) and 3D uploads are kept | cli (model3d), serve |
| `NS_M3D_*` | - | every NS_M3D_ setting in nextcuda.conf is passed to the 3D server | cli (model3d serve) |
| `NS_M3D_HY_TOKENS` | 3072 (2mini), 4096 (2.1) | the shape's latent tokens (Tencent's turbo example samples the turbo decoder's 512: coarser) (--opt-tokens) | model3d hunyuan3d |
| `NS_M3D_HY_DECODE` | fast | fast: the grid decoded coarse to fine, only near the surface (FlashVDM's hierarchical decoding); dense: every point (--opt-decode) | model3d hunyuan3d |
| `NS_M3D_HY_CHUNK` | by the decoder's width | points the shape decoder queries at once (--opt-chunk) | model3d hunyuan3d |
| `NS_M3D_HY_PAINT` | 1 | 0: 2.1 loads without its paint model (no textures; ~6.5 GiB less) even when the paint files are there (--opt-paint) | model3d hunyuan3d |
| `NS_M3D_HY_PAINT_STEPS` | 15 | the texture's UniPC steps (--opt-paint-steps) | model3d hunyuan3d |
| `NS_M3D_HY_PAINT_KEEP_MIB` | 3072, or 42 % of the free memory less 1.2 GiB, at least 1280 | the paint run's arena for what outlives a block (MiB); past it a run spills to plain allocations | model3d hunyuan3d |
| `NS_M3D_HY_PAINT_TMP_MIB` | 4096, or 58 % of the free memory less 1.2 GiB, at least 1792 | the paint run's arena for a block's temporaries (MiB) | model3d hunyuan3d |
| `NS_M3D_HY_PAINT_TRACE` | off | Debug: set: the paint-only engine prints the card's free memory at each phase on stderr | model3d hunyuan3d |
| `NS_M3D_AAM_PROFILE` | off | Debug: set: AnimateAnyMesh waits for the GPU after each named step of the flow and prints the totals (slower; shows where the time goes) | model3d animateanymesh |
| `NS_M3D_AAM_TRAJ` | max(512, vertices / 8) | AnimateAnyMesh: the trajectory tokens DyMeshVAE samples (more: finer motion, slower) (--opt-traj; per request too) | model3d animateanymesh |
| `NS_M3D_UNIMATE_FACING` | auto | UniMate: which way the rig looks (auto, +z, -z, +x, -x): auto reads the sides in the joint names (Left / Right), else finds the rig's mirror symmetry and the feet's direction, else takes +Z; a wrong facing turns the walk sideways or backwards (--opt-facing; per request too) | model3d unimate |
| `NS_M3D_UNIMATE_NAMES` | auto | UniMate: auto cleans the joint names by rules (a name nothing recognizes is Bone); structure leaves the names out, the model reading the skeleton's graph, rest pose and depths alone (--opt-names; per request too) | model3d unimate |
| `NS_M3D_UNIRIG_BEAMS` | 15 | UniRig: the skeleton decoder's beams, sampled as UniRig's inference (1: greedy, the same skeleton every time) (--opt-beams; per request too) | model3d unirig |
| `NS_M3D_UNIRIG_PROFILE` | off | Debug: set: UniRig waits for the GPU after each named step and prints the totals (slower; shows where the time goes) | model3d unirig |
| `NS_M3D_SKINTOKENS_BEAMS` | 10 | SkinTokens: the decoder's beams, sampled as the demo (1: greedy, the same rig every time) (--opt-beams; per request too) | model3d skintokens |
| `NS_M3D_SKINTOKENS_SKIN_END` | upstream | SkinTokens: where the skin tokens end - upstream (the demo's: the last joint's fourth token is the end token, code 0) or fix (the model says it) (--opt-skin-end; per request too) | model3d skintokens |
| `NS_M3D_RIGNET_FACES` | 4000 | RigNet: the triangles the mesh is decimated to before rigging (the weights go back to every vertex of the input) (--opt-faces; per request too) | model3d rignet |
| `NS_M3D_RIGNET_BANDWIDTH` | the learned 0.0429 | RigNet: the joints' mean-shift bandwidth (smaller: more, closer joints) (--opt-bandwidth; per request too) | model3d rignet |
| `NS_M3D_RIGNET_THRESHOLD` | 1e-5 | RigNet: the joints' density threshold (lower: more joints) (--opt-threshold; per request too) | model3d rignet |
| `NS_M3D_T2_PROFILE` | off | TRELLIS.2 / Pixal3D: set: each stage's time and the card's memory on stderr, and the run's peak (the card's free memory watched every 50 ms) (--opt-profile) | model3d trellis2 |
| `NS_M3D_T2_RESIDENT` | off | TRELLIS.2 / Pixal3D: set: every model stays loaded after its stage (faster repeats; ~11 GiB of weights on the card) - by default each stage loads its model and drops it after (--opt-resident) | model3d trellis2 |
| `NS_M3D_PX_SS_FLOW_MV` | unset (the card's half GGUF) | Pixal3D: the multi-view sparse-structure flow's file, over the entry's `ss_flow_mv`: the float32 safetensors, or a Q8_0 GGUF made by `nextcuda model3d flow-q8` | model3d trellis2 |
| `NS_M3D_PX_SHAPE_FLOW_512_MV` | unset (the card's half GGUF) | Pixal3D: the multi-view 512 shape flow's file, over `shape_flow_512_mv` (as above) | model3d trellis2 |
| `NS_M3D_PX_SHAPE_FLOW_1024_MV` | unset (the card's half GGUF) | Pixal3D: the multi-view 1024 shape flow's file, over `shape_flow_1024_mv` (as above) | model3d trellis2 |
| `NS_M3D_PX_TEX_FLOW_1024_MV` | unset (the card's half GGUF) | Pixal3D: the multi-view texture flow's file, over `tex_flow_1024_mv` (as above) | model3d trellis2 |

## Diffusion kernels: `NSD_*`

`kernels/diffusion`, shared by the image, audio and video engines. Read with getenv when the kernels first need them: set them in nextsycl.conf (forwarded as `NSD_*`) or with `--opt-NAME` where the engine declares one.

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NSD_*` | - | every NSD_ setting in nextsycl.conf is passed to the image, audio and video servers | cli (image serve, audio serve, video serve) |
| `NSD_ATTN` | sage | onednn: long sequences' attention on oneDNN's fused kernel, not SageAttention (int8 q, k) (--opt-attn, video) | kernels:diffusion (image, audio, video) |
| `NSD_ATTN_ROWS` | 8192 | query rows a fused attention call takes (at least 16) (--opt-attn-rows, video) | kernels:diffusion (image, audio, video) |
| `NSD_ATTN_TABLE_MB` | 1536 | the most score-table memory (MiB, at least 64) a chunk of unfused attention may take | kernels:diffusion (image, audio, video) |
| `NSD_FLASH` | on | 0: no flash attention (libnextsycl-flash.so); oneDNN's fused SDPA instead | kernels:diffusion (image, audio, video) |
| `NSD_MEM_FRACTION` | 0.94 | the share of the card (0.05-0.97) the kernels' allocations and scratch may hold (--opt-mem-fraction, video) | kernels:diffusion (image, audio, video) |
| `NSD_NORM_SCALAR` | off | Debug: set: the element-a-work-item norm and RMS-RoPE kernels, not the 16-byte vector ones | kernels:diffusion (image, audio, video) |
| `NSD_POISON` | off | Debug: set: every allocation filled with 0xff (finds reads of unwritten memory) | kernels:diffusion (image, audio, video) |
| `NSD_PROFILE` | off | set: the kernels' times by part (int8 linears, attention) and the video decoder's, on stderr; waits after each (--opt-profile, video) | kernels:diffusion (image, audio, video), video h3 |
| `NSD_ROTQ_SPLIT` | off | Debug: set: the int8 linear's rotation, scales and quantize as separate passes, not one fused kernel | kernels:diffusion (image, audio, video) |
| `NSD_SAGE_MIN_S` | 8192 | the shortest sequence SageAttention takes; shorter stay on oneDNN (--opt-sage-min-s, video) | kernels:diffusion (image, audio, video) |
| `NSD_SWIGLU_SCALAR` | off | Debug: set: the plain SwiGLU kernel, not the 16-byte vector one | kernels:diffusion (image, audio, video) |

## Strata kernels: `STRATA_*` (gone)

nextcuda carried a copy of Strata's CUDA i-quant kernels for Nemotron-H (`kernels/llm/nemotronh/third_party/strata`,
reading `STRATA_OLD_IQ_MMVQ` and `STRATA_GROUPED_V1`) until 2026-11-13; its products are nextcuda's own now
(`kernels/llm/nemotronh/nh_iq.cu`), and nothing reads a `STRATA_*` variable. (The longer table that stood here was
nextsycl's, for its own vendored Strata.)

## Tests and checks

Inputs of the checks and unit tests that need files outside the repository (unset: the test is skipped), and the parity tools.

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NS_GATE_HOST` | this machine | the merge gate's GPU box over ssh (the project's: brainiac-nvidia); empty or `local`: this machine, no ssh (a contributor's own card) | tooling/gate.sh |
| `NS_GATE_DIR` | nextcuda-gate under ~ over ssh, ~/.cache/nextcuda-gate here | the gate's build copy on that box (its own dist, nextcuda.conf and a copy of the registry) - never the service's files | tooling/gate.sh |
| `NS_GATE_BUILD` | ~/.cache/nextcuda-gate | where the gate builds <head>'s program here (its tree and its target-trixie) | tooling/gate.sh |
| `NS_GATE_LOCK` | ~/.nextcuda-gpu.lock | the lock file every GPU run of the gate takes (flock); `none`: no lock | tooling/gate.sh |
| `NS_GATE_GPUS` | each engine's `gpus` (brainiac-nvidia's) | the GPUs (or sets, `0,1`) the gate runs on, space separated (a contributor's box: its own) | tooling/gate.sh |
| `NS_GATE_PATHS` | - | FROM=TO[,FROM=TO]: the baselines' model paths (in `run`: brainiac-nvidia's) where they are on this box | tooling/gate.sh |
| `NS_GATE_RECORD` | 0 | 1: write the measured values into tooling/gate-baselines.json instead of comparing - under each card's id, with what it reports and the box | tooling/gate.sh |
| `NS_GATE_WAIT` | 7200 | seconds a run waits for the box to be idle (no other process on its GPUs, nothing running or queued for the creative platform) before it is skipped | tooling/gate.sh |
| `NS_GATE_SKIP_BUILD` | 0 | 1: run what the build copy holds already (a second pass over the same <head>) | tooling/gate.sh |
| `LLAMA` | - | deepseek41's kernel check: the llama.cpp checkout whose ggml-quants.c it links (the decoders' reference) | kernels/llm/deepseek41/test/build.sh |
| `DIST` | - | deepseek41's kernel check: the directory of the libnextcuda-llm.so it links (OUT: where the check and a copy of the library go) | kernels/llm/deepseek41/test/build.sh |
| `NC_Z3_EDIT_DUMP` | unset | a directory: speech editing's first region's prompt written there for the reference (ids.npy, ids.cond.json) | audio zonos3 (check) |
| `NC_Z3_ENC_DUMP` | unset | a directory: the reference encoder's first lane's stages as .npy, named as zac-encoder-cli --dump names them | audio zonos3 (check) |
| `NC_Z3_ENC_F32` | 0 | 1: the reference encoder in float32 activations and matrices instead of the production BF16 recipe (a diagnostic) | audio zonos3 (check) |
| `NS_CHECK_COND` | the reference's cond_latents.npy | edit-dit check: a raw float32 file of condition latents to use instead | image qwenimage21 (check) |
| `NS_CHECK_EMBEDS` | the reference's embeddings | edit-dit check: a raw float32 file of embeddings to use instead (the engine's own, to see their effect) | image qwenimage21 (check) |
| `NS_CHECK_NOISE` | the reference's noise.npy | edit-dit check: a raw float32 noise file to use instead | image qwenimage21 (check) |
| `NS_CHECK_PICTURE` | edit-pre check fails | edit-pre check: the original picture (PNG) resized and compared with the reference's | image qwenimage21 (check) |
| `NS_CHECK_PROMPT` | no ids compared | edit-te check: an edit prompt whose token ids are compared with the reference's | image qwenimage21 (check) |
| `NS_CHECK_SAVE` | off | llm check: DIR gets this engine's tensors too (<name>.f32), beside the reference's | cli (llm check) |
| `NS_DUMP_DIR` | ns-dump | Directory llama-ns-dump writes its float32 tensors and index.tsv to | reference/llama-dump (ns-dump.cpp, llama.cpp parity tool) |
| `NS_DUMP_RE` | the GLM layer outputs (inp_embd, attn_norm-N, l_out-N, result_output, ...) | Regex of the llama.cpp graph tensor names llama-ns-dump writes | reference/llama-dump (ns-dump.cpp, llama.cpp parity tool) |
| `NS_DUMP_PROMPT` | unset (-p) | a file whose bytes are the prompt as they are (special tokens parsed) | reference/inkling2 (ink-dump.cpp, llama.cpp parity tool) |
| `NS_DUMP_GEN` | 0 | greedy tokens llama-ink-dump generates after the prompt (gen.txt: each with its top-1 / top-2 gap) | reference/inkling2 (ink-dump.cpp, llama.cpp parity tool) |
| `NS_DEQ_ROWS` | 4096 | rows of each tensor deq-ref writes (ggml's dequantize_row_* output, for `llm kernels` with NS_INK2_DEQ_REF) | reference/inkling2 (deq-ref.cpp, ggml parity tool) |
| `NS_MM3_CHECK_STEPS` | 3 | chunks check: flow steps a window | audio minimaxmusic3 (check) |
| `NS_TEST_H3_TOKENIZER` | test skipped | the H3 tokenizer's directory (vocab.json, merges.txt, tokenizer_config.json) for its reference-match test | video h3 (cargo test) |
| `NS_TEST_STARVECTOR_TOKENIZER` | test skipped | StarVector's tokenizer.json, for its prompt / stop tokens and decoding test | image starvector (cargo test) |
| `NS_TEST_WHISPER_CONFIG` | test skipped | whisper-large-v3-turbo's config.json for its sizes' test | audio whisper (cargo test) |
| `NS_TEST_WHISPER_GENERATION` | test skipped | whisper-large-v3-turbo's generation_config.json (with NS_TEST_WHISPER_TOKENIZER) for the vocabulary, rules and alignment tests | audio whisper (cargo test) |
| `NS_TEST_WHISPER_REF` | test skipped | a folder of reference/whisper/ref.py dumps (short/, long/, song/): the mel, greedy-rule, alignment and placement tests against openai-whisper | audio whisper (cargo test) |
| `NS_TEST_WHISPER_TOKENIZER` | test skipped | whisper-large-v3-turbo's tokenizer.json for the byte-level tokenizer test and the vocabulary tests | tests (crates/tok), audio whisper (cargo test) |
| `NS_TEST_NH_BLOCKS` | test skipped | a folder of rows of Nemotron 3.5 Super's expert blocks (`TYPE_role.bin` + `.txt`: "rows cols tensor") for the CPU products' tests on the file's own blocks | llm nemotronh (cargo test) |
| `NS_TEST_QWEN_TOKENIZER` | test skipped | a Qwen3-VL tokenizer.json for the tokenizer test (with NS_TEST_QWEN_TOKENS) | tests (crates/tok) |
| `NS_TEST_QWEN_TOKENS` | test skipped | the reference pipeline's tokens.json the tokenizer test compares against | tests (crates/tok) |
| `NS_X_INT8` | - | fixture: an option table's variable in the --opt-NAME unit tests (never read by an engine) | tests (crates/core options) |
| `NS_X_SIGMAS` | - | fixture: an option table's variable in the --opt-NAME unit tests (never read by an engine) | tests (crates/core options) |
| `NS_X_DRAFTS`, `NS_X_PLACE`, `NS_X_CHUNK` | - | fixtures: an option table's variables in the silo variant settings unit tests (never read by an engine) | tests (crates/core options) |

## Build

Read by `build.sh`, `kernels/build.sh`, `wfe/build.sh` and the scripts beside them; `NS_VERSION` also at compile time.

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `AOT` | bmg-g31 | the GPU the kernels are compiled ahead for (empty: SPIR-V, JIT at first use) | build (kernels/build.sh) |
| `DNNL` | /opt/onednn | oneDNN's install (headers, libdnnl) for the diffusion, image, video and audio kernels | build (kernels/build.sh) |
| `JOBS` | 8 | compiles run at a time | build (kernels/build.sh) |
| `LINK_ANYWAY` | off | set: link the libraries even when a source failed to compile | build (kernels/build.sh) |
| `NODE` | node on PATH, else ~/.local/bin/node | the node that runs the vendored TypeScript compiler | build (wfe/build.sh) |
| `NS_ARK` | /opt/ark/auto_round_kernel | ARK's checkout for the flash-attention library (skipped without its headers) | build (kernels/build.sh) |
| `NS_SHOT_PICTURES` | none | two pictures, comma-separated: shoot.py also shoots an edit (not checked: Python) | docs/screenshots/shoot.py |
| `NS_SYCL_TLA` | /opt/sycl-tla | sycl-tla's headers for the flash-attention library | build (kernels/build.sh) |
| `NS_VERSION` | ./version.sh (yy.mmdd.###); "dev" if cargo built without it | the version compiled in (read at compile time, option_env!) | build (build.sh), cli, serve |
| `NS_WFE` | http://localhost:8086 | the running server `wfe/build.sh --check` smoke-tests (not checked: JavaScript) | build (wfe/check.mjs) |
| `NS_STATE_SAMPLE` | - | a saved /internal_api/state answer the ignored test `live_state_sample_is_a_state` checks against its type (`cargo test -p nextcuda-serve live_state -- --ignored`) | test (nextcuda-serve) |
| `ONLY` | every source | compile only these kernel sources, space-separated | build (kernels/build.sh) |

## System variables read

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `ONEAPI_DEVICE_SELECTOR` | level_zero:* when the program re-runs a command in the image | which devices the SYCL runtime offers (oneAPI's own variable) | cli, the oneAPI runtime |
| `HOME` | /tmp | the base of the default paths (~/.config/nextsycl.conf, the registry, the output and cache directories) | cli, serve, models |
| `USER` | empty | whose processes `restart` looks for (pgrep -u) | serve |
| `XDG_RUNTIME_DIR` | /tmp | the base of the socket directory (nextsycl/) and the front door's run logs (nextsycl-serve/) | cli, serve |

| `KEEP_BF16` | empty | 1: convert.sh keeps the bfloat16 GGUF beside the Q4_K_M it quantizes from it | tooling/nemotron-labs-image/convert.sh |
| `LLAMA_CPP` | ~/llama.cpp | the llama.cpp checkout whose convert_hf_to_gguf.py and llama-quantize convert.sh runs | tooling/nemotron-labs-image/convert.sh, tooling/nemotron-labs-cascade-3/convert-nvfp4.sh |
| `NLI_DECODER`, `NLI_CODES`, `NLI_GRID`, `NLI_OUT` | none | the ignored real_decoder test: the decoder's safetensors, the codes (comma separated), the grid (rows,cols), the PNG to write | image/nemotronimage (test) |
| `NS_JANUS_TEMPERATURE` | 1 | Janus-Pro: the picture tokens' sampling temperature (the engine option temperature) | image/janus |
| `NS_LLAMA_CHUNK` | 512 | the llama engine: a prompt pass's rows (the engine option chunk) | llm/llama |
| `NS_LLAMA_RESERVE_MIB` | 600 | the llama engine: VRAM left free when planning the largest context (the engine option reserve-mib) | llm/llama |
| `NS_NLI_TEMPERATURE` | 0.9 | Nemotron-Labs-Image: the codes' sampling temperature (the engine option temperature) | image/nemotronimage |
| `NS_NLI_TOP_P` | 1 | Nemotron-Labs-Image: nucleus sampling over the codes (the engine option top-p) | image/nemotronimage |
| `NS_NLI_PREVIEW_EVERY` | 8 | Nemotron-Labs-Image: decode a preview every so many rows of codes, 0 none (the engine option preview-every) | image/nemotronimage |
| `NS_USVG_WEIGHTS` | half | Unlimited-SVG: the decoder's weights as loaded (the engine option weights) | image/unlimitedocr |
| `NS_PLATFORM_DIR` | ../vibe-creative-platform | the platform checkout the vendored rpcgen is compared with (a test) | glue/serve (test) |
| `PY` | python3 | the Python convert.sh runs llama.cpp's converter with (one with torch, safetensors, gguf) | tooling/nemotron-labs-image/convert.sh, tooling/nemotron-labs-cascade-3/convert-nvfp4.sh |
