# Ergo's reference

llama.cpp `6790357d4` (2026-12-12, Ergo since `9b4a75c47`, PR 33485) with `llama.cpp.patch` (Ergo's layer inputs tapped
for the drafter, the tool's target), built in a container outside the repository, in `~/models/nextcuda/ergo/ref`.

- `build.sh cpu|cuda` builds it; `run.sh cpu|cuda LIST OUT [options]` runs `ergo-ref` over a list of prompts (a line:
  name, prompt file, tokens to generate, dump level), under the RAM lock. `DRAFT=1` runs the DSpark drafter at every
  position of each trajectory too.
- `ergo-ref.cpp`'s head comment has the file formats (raw little-endian, an `index.json` of shapes a prompt).
- `analyze.py routes|draft OUT/*` the routing skew and the draft's acceptance, with a cost model of the passes.
- `list-short.tsv`: every layer's intermediate rows of a short prompt; `list-parity.tsv`: four prompts for the engine's
  greedy parity, `long` over the 512-token window; `list-trace.tsv`: the routing traces.
