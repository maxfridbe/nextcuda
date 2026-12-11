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
| `NC_FLASHVSR_SPLIT` | 17,13 on two cards, 30 on one | the FlashVSR DiT's 30 blocks over the model's cards, in order (`--opt-split`); the first card also holds the LQ projection | image flashvsr |
| `NC_PROPAINTER_ARENA` | 1 | ProPainter's arena on its card, in GiB (`--opt-arena_gib`): the small temporaries and the convolutions' columns; the large activations are allocations of their own | image propainter |
| `NC_PROPAINTER_PRECISION` | half | ProPainter's matrix products: `half` (IEEE half inputs and weights accumulated in float32 on the tensor cores, as the script's --fp16) or `float` (float32 throughout: the script's default, what `image check` compares by default) | image propainter |
| `NC_PROPAINTER_PROFILE` | 0 | 1: ProPainter logs where a clip's time went at its end (seconds a frame in RAFT, the flow completion, the propagation and the windows) | image propainter |
| `NC_FLASHVSR_DECODER` | first | the card FlashVSR's decoder runs on: first or last of the model's cards (`--opt-decoder`) | image flashvsr |
| `NC_FLASHVSR_PROFILE` | 0 | 1: FlashVSR waits for its cards at each stage and logs where a clip's time went | image flashvsr |
| `NC_FLASHVSR_PIPELINE` | 1 | 0: FlashVSR's cards take turns instead of overlapping (the second card's blocks for a chunk beside the first card's decoding of the one before) | image flashvsr |
| `NC_FLASHVSR_CONV` | implicit | im2col: FlashVSR's decoder convolutions unfolded and multiplied by cuBLAS (the first path) instead of its implicit-GEMM kernel | image flashvsr |
| `NS_SVG_DUMP` | 0 | 1: `nextcuda image svg-check` writes its own pixels and point gradients beside the reference's (nextcuda_pre.npy, nextcuda_g_points.npy) | image svgrender |
| `NC_FLASHVSR_TILE` | auto | 1: FlashVSR runs a clip in tiles over segments even when it fits the cards whole; 0: never (a size too big is refused); auto: in tiles when the cards cannot hold it whole (x4 of 864 x 480) | image flashvsr |
| `NEXTCUDA_URL` | http://127.0.0.1:8000 | the front door tooling/test_vsr_frontdoor.sh sends its clips to | tooling |
| `NEXTCUDA_BIN` | ../dist/nextcuda beside the script | the program tooling/test_upscale_names.sh starts its two servers with | tooling |
| `NEXTCUDA_TOKEN` | serve.json's token | the token tooling/test_vsr_frontdoor.sh sends | tooling |

`NC_*` (the prefix) is read from `nextcuda.conf` and the environment into every image engine's load settings.

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `CUDA_DEVICE_ORDER` | PCI_BUS_ID (set by the program when unset) | how CUDA numbers the GPUs: nvidia-smi's order, not fastest first | runtime (every kind) |
| `NEXTCUDA_LIB` | the copy inside the binary, else the library beside the executable | the kind's kernel library to load (a `libnextcuda-<kind>.so` path; set, the copy inside the binary is not used) | runtime (every kind) |
| `NS_LIB_FROM_DISK` | unset: the kernel libraries are read from inside the binary (when it was built with them: `tooling/deploy.sh` with `EMBED=1`) | `1`: open `libnextcuda-<kind>.so` from the files beside the executable instead (rebuild a kernel without relinking the program) | runtime (every kind), cli |
| `NS_WFE_FROM_DISK` | unset: the front ends are read from inside the binary | `1`: read the pages and modules from `dist/wfe` instead of the embedded copy (edit a page and reload, no rebuild) | serve, studio, image/audio/model3d servers, cli |

### Build

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `TOOLCHAIN_IMAGE` | localhost/nextcuda-toolchain | the debian:trixie image the Rust program is built in (made from `tooling/Containerfile` when missing) | build |
| `CONTAINER_TOOL` | podman, else docker | the container program for that build | build |
| `CUDA_HOME` | /usr/local/cuda | the CUDA toolkit | build (kernels) |
| `NVCC` | $CUDA_HOME/bin/nvcc | the CUDA compiler | build (kernels) |
| `ARCHS` | 86 120 | the GPU architectures kernels are built for (the 3060, the 5070; PTX of the newest) | build (kernels) |
| `OUT` | ../dist | where the libraries go | build (kernels) |
| `OBJ` | ../target/kernels | the object files | build (kernels) |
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
| `NS_AUDIO_PORT` | 8087 | the audio server's port, as the front door reaches it | serve |
| `NS_AUDIO_PORT2` | 8097 | the second audio server's port (`audio start --slot 1`): a model enabled on two cards runs on both while its work keeps the first busy; 0: one server | serve |
| `NS_SPEECH_NORMALIZE` | 1 | 0: speech's text as sent (by default math and code symbols are said as words - √ "square root of", = "equals", d_k "d sub k" - and markdown's marks dropped; a request's `normalize: false` too) | serve (audio) |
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
| `NS_PROFILE` | off | Time the passes by section (1: GPU synced at each boundary; gpu: device timestamps, no syncs; deepseek2: 1 its decode passes, prompt its prompt passes) (--opt-profile) | llm glm5next, llm qwen35 (NS_Q35_PROFILE needs gpu), llm deepseek2, kernels:ns (gpu: profiling queues) |
| `NS_SPLIT` | even by layer count (glm5next); planned by free VRAM (qwen4exp, qwen35) | Layers per GPU. glm5next: A,B,... layer counts of each GPU but the last; qwen4exp, qwen35: the first layer of each GPU after the first (same for two GPUs) (--opt-split) | llm glm5next, llm qwen4exp, llm qwen35 |
| `NS_VRAM_GUARD_GIB` | glm5next: off; qwen4exp: 1.5 | VRAM (GiB) to keep free. glm5next: a prompt read stops with an error once a GPU has less free after a chunk; qwen4exp: the load plan's margin a GPU (--opt-vram-guard-gib) | llm glm5next, llm qwen4exp; cli (passes it to the container) |

### glm5next

GLM-5.3 (`llm/glm5next`, `kernels/llm/glm5next`; docs/glm5next.md).

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NS_ARENA_MIB` | max(1 GiB, ~660 KiB a token of the prompt chunk) | MiB of each GPU's arena for the prompt path's temporaries (--opt-arena-mib) | llm glm5next |
| `NS_DECODE_DIRECT` | 0 | Experiment: 1 = decode reads host-slot experts in place instead of making them resident | llm glm5next |
| `NS_DECODE_LANES` | 4 | Experiment: lanes a row in decode's grouped MoE kernels (also a verify pass's) | llm glm5next |
| `NS_DENSE_F16` | 1 | Experiment: 0 = only the experts take the fp16 XMX prompt path, not the dense matrices | llm glm5next |
| `NS_DRAFTS` | 1 | Drafts a verify pass checks: 1, or 2 (the draft block chained on its own output) (--opt-drafts) | llm glm5next |
| `NS_ESIMD_MAX` | the GPU's limit (B70 256, B65 128) | Experiment: most tokens of an expert the ESIMD gate/up kernel takes; 0 = never | llm glm5next |
| `NS_EXPERT_PROFILE` | none (cli service sets /cache/expert-profile.txt) | File of layer expert weight lines (qwen4: Basalt's binary profile): which experts fill VRAM first at load; the server writes decode's requests to it at stop (--opt-expert-profile) | llm glm5next, serve (llm server, saves it) |
| `NS_FREE_MISSES` | 0 | Debug: 1 = decode's expert misses read resident slots instead (WRONG output; the speed with no copies) | llm glm5next |
| `NS_FUSED_DOWN_MAX` | 128 | Experiment: most tokens of an expert the fused down kernel takes in prompt chunks (Q2_K only); 0 = never | llm glm5next |
| `NS_FUSED_MAX` | 64 | Experiment: most tokens of an expert the fused gate/up kernel takes in prompt chunks (oneMKL above); 0 = never | llm glm5next |
| `NS_HC_FUSED` | 1 | Experiment: 0 = the hyper-connection pre-mix as separate steps, not the fused two-launch kernel | llm glm5next |
| `NS_KDA_COLS` | by GPU size (4 at 200+ compute units, else 8) | Experiment: columns a sub-group in the KDA scan kernel: 1, 2, 4 or 8 | kernels:llm glm5next |
| `NS_KV` | q8 | The MLA latent cache's form: q8 (544 bytes a token and layer) or f16 (1,024) (--opt-kv) | llm glm5next; cli (passes it to the container) |
| `NS_LEND` | 1 | 0 = the prompt arena does not hold experts while no chunk needs it (--opt-lend) | llm glm5next |
| `NS_MLA_DEC` | 1 | Experiment: 0 = decode widths take the generic MLA attention kernel, not the 512-latent decode one | kernels:llm glm5next |
| `NS_MLA_HG` | 1 head a work-group | Experiment: 4 = 4 heads a work-group in prompt-chunk MLA attention (measured slower) | kernels:llm glm5next |
| `NS_MLA_KERNEL` | 0 | Experiment: 1 = prompt chunks take the per-row MLA attention kernel, not the GEMM path | llm glm5next |
| `NS_MMVQ_IQ_FIRST` | 0 | Experiment: 1 = decode mat-vec tries the IQ kernels before the tuned dense ones | kernels:llm glm5next |
| `NS_NGRAM` | 0 | Up to K (1..4) tokens drafted from the context's repeats (prompt lookup); 0 = the draft block's (--opt-ngram) | llm glm5next |
| `NS_PIPELINE` | 1 | 0 = a long prompt's chunks on two GPUs run in turn, not pipelined (--opt-pipeline) | llm glm5next |
| `NS_PIPE_TRACE` | 0 | Debug: each pipeline stage's time a chunk and the GPUs' free VRAM | llm glm5next; cli (passes it to the container) |
| `NS_PREFETCH` | 8 | Experts swapped in ahead of their layer, at most, a layer; 0 = none (--opt-prefetch) | llm glm5next |
| `NS_PREFETCH_P` | 0.6 | Experiment: chance of use from which a guessed expert is fetched ahead | llm glm5next |
| `NS_PREFILL_CHUNK` | 6144 (64..8192) | Tokens a prompt chunk (--opt-prefill-chunk) | llm glm5next; cli (passes it to the container) |
| `NS_PROFILE_PART` | all parts | Debug: with NS_PROFILE, only part (GPU) i's sections | llm glm5next |
| `NS_PROMPT_DEQUANT` | 0 | Experiment: 1 = prompt chunks take the float32 expanded-GEMM MoE path | llm glm5next |
| `NS_PROMPT_F16_MIN` | 1024 | Experiment: prompt chunks of this many tokens or more multiply in fp16 on the XMX units; 0 = never | llm glm5next |
| `NS_PROMPT_LANES` | 32 | Experiment: lanes a row in prompt chunks' grouped MoE kernels | llm glm5next |
| `NS_SPEC_DRAFT_TEMP` | 1.0 | The draft distribution's temperature relative to the request's (--opt-spec-draft-temp) | llm glm5next |
| `NS_SPEC_SAMPLING` | 1 | 0 = argmax drafts, accepted when the sampled token is them, instead of speculative sampling (--opt-spec-sampling) | llm glm5next |
| `NS_SPLIT_COPY` | 1 | Experiment: 0 = an arriving expert's gate/up waits until its down is in too | llm glm5next |
| `NS_SWAP_WAIT` | 0 | Experiment: 1 = decode's expert swaps wait for the GPU's queued work first (not needed) | llm glm5next |
| `NS_TRACE_EXPERTS` | off | Debug: FILE to append every decode expert request to (GPU, tick, layer, experts) for offline policy studies | llm glm5next |
| `NS_TRACE_GUESS` | off | Debug: FILE to append the next two layers' router guesses on this layer's input (16 best a row), for scoring prefetch | llm glm5next |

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
| `NS_QW4_DRAFT_MAP` | unset | A llamAmpere `llama-mtp-vocab-v1` shortlist (e.g. its `docs/mtp-vocab/flash_next_65536.txt`): the MTP draft head becomes those rows of the head as Q4_0, built at load | llm qwen4 |
| `NS_QW4_PIPESTOP` | 0.88 | Stop drafting once the drafter's top-1 probability falls below this (llamAmpere's PIPESTOP); 0: always NS_QW4_DRAFTS drafts | llm qwen4 |
| `NS_QW4_COPY_FIRST` | 4 | llamAmpere's copy-first: when the last `NS_QW4_COPY_FIRST_MIN` (8) tokens repeat an earlier stretch of the session, verify up to this many tokens copied from it instead of drafting (span starts at `NS_QW4_COPY_FIRST_START` 3, doubles on a full accept; `NS_QW4_COPY_FIRST_COOL` 2 rounds off after a poor one); 0: off | llm qwen4 |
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
| `NS_QW4_SELECT_SPLIT` | 1 | 0: the indexer's top-k a block a row; 1: llamAmpere's two-stage split (chunks keep their top k in parallel, one block a row picks from the candidates; exact) once a row has 16 k groups | llm qwen4 |
| `NS_QW4_IDX_MMA` | 1 | 0: the indexer's scores on the float cores (a warp a row and group); 1: on the tensor cores (prompt rows 32 x 64 groups a block, decode rows 8 x 128) | llm qwen4 |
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
| `NS_QW4_CHUNK` | 512 | A prompt pass's rows (32..2048) (--opt-chunk) | llm qwen4 |
| `NS_QW4_EXACT` | 0 | Check: 1 = no product rounds its activations (float32-row kernels, else the matrix expanded to float32 and cuBLAS): the engine against the reference without the Q8_1 / int8 rows | llm qwen4 |
| `NS_QW4_EXPERTS_VRAM` | as many as fit | Experts in VRAM slots at most (0: every expert read from host memory: a measurement) (--opt-experts-vram) | llm qwen4 |
| `NS_QW4_FUSE` | 1 | 0: one-row passes through the separate launches (7 a hyper-connection read, 14 a DeltaNet) instead of the fused ones (3, 8) | llm qwen4 |
| `NS_QW4_HOST_EXPERTS` | by the link | Where the experts with no VRAM slot run: `gpu` (read in place from host memory) or `cpu` (computed from their host copy: IQ4_XS / Q4_K); default `cpu` when a 32 MiB copy to the card runs under 4 GB/s (the 3060's PCIe x1 slot) | llm qwen4 |
| `NS_QW4_CPU_CHECK` | 0 | Check: 1 = with the GPU computing every expert, the CPU's products for every pair too, the largest difference printed a layer | llm qwen4 |
| `NS_QW4_CPU_THREADS` | half the CPU's threads | Threads for the CPU's experts (they spin through a decode layer: more than half starves the thread driving the GPU) | llm qwen4 |
| `NS_QW4_IO_THREADS` | 16 | Threads reading a pass's n-gram rows from the file at once (a decode token's 16 rows mostly miss the page cache) | llm qwen4 |
| `NS_QW4_INK_MV` | 0 | Experiment: 1 = the F32 / BF16 / Q8_0 decode products through inkling2's kernel instead of this engine's | llm qwen4 |
| `NS_QW4_PROMPT_INT8` | 0 | Experiment: 1 = a prompt's dense products on qwen35's int8 tiles (activations rounded to 8 bits: +6% perplexity at 3K tokens) instead of half GEMMs | llm qwen4 |
| `NS_QW4_DRAFTS` | qwen4 (GGUF): tokens the MTP layer drafts a step (default 1, at most 3; 0: none). `NS_QW4_MTP_SWAP=1` reads `eh_proj` the other way round (a check) |
| `CLOCK_THREADS` | qwen4 test only (cpu.rs, the ignored expert-product clock): threads in the pool (default 8) |
| `CLOCK_ARM` | qwen4 test only (cpu.rs clock): 1 arms the pool before each call |
| `NS_QW4_RING` | 1 | A decode pass's CPU experts through a ring (Basalt's doorbell: the GPU posts each layer to pinned memory, a host thread answers, one GPU thread waits; the host launches the whole pass without stopping); 0: the oldest path, a blocking read and upload a layer. Exact; nsys: the GPU's idle 11.5 -> 3.8 ms a token, wall-clock within noise of the per-layer pinned wait it replaced (53.1 vs 54.2 tok/s, 4 prompts) | llm qwen4 |
| `NS_QW4_PROFILE` | `NS_EXPERT_PROFILE`, else expert-profile.qw4, else the pack's `.prof` beside the model | The expert profile that decides which experts the load puts in VRAM (Basalt's format) (--opt-profile) | llm qwen4 |
| `NS_QW4_RESERVE_MIB` | 600 | VRAM left free after the context and the experts are placed (--opt-reserve-mib), besides the kept graphs' room (`NS_QW4_GRAPHS_KEPT`) | llm qwen4 |
| `NS_QW4_ROWS` | off | Check: N = forward_rows reads its rows in passes of at most N (1: the decode path for every row) | llm qwen4 |
| `NS_QW4_STAGE` | 64 (NVFP4), 192 (GGUF) | Experts' room in VRAM for a prompt pass's host experts. NVFP4: copied in once a layer (0: read in place by every group of 16 rows). GGUF on a fast link: two halves, the next layer's host experts copied on the copy lane while a layer computes (0: read in place) | llm qwen4 |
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
