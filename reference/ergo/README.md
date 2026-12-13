# Ergo's reference

llama.cpp `6790357d4` (2026-12-12, Ergo since `9b4a75c47`, PR 33485) with `llama.cpp.patch` (Ergo's layer inputs tapped
for the drafter, the tool's target), built in a container outside the repository, in `~/models/nextcuda/ergo/ref`.

- `build.sh cpu|cuda` builds it; `run.sh cpu|cuda LIST OUT [options]` runs `ergo-ref` over a list of prompts (a line:
  name, prompt file, tokens to generate, dump level), under the RAM lock. `DRAFT=1` runs the DSpark drafter at every
  position of each trajectory too.
- `ergo-ref.cpp`'s head comment has the file formats (raw little-endian, an `index.json` of shapes a prompt). Level 4 of
  a list line drafts over another run's `tokens.i32` and `taps.f32` without passing the target (`SMALLRAM=1`).
- The drafter's values reach 1.9e5 in its last layers: in llama.cpp its cache must be float32 **and** flash attention off
  (`ergo-ref` does both), or every draft is NaN and token 0, without an error.
- `analyze.py routes|draft OUT/*`: the routing skew and the draft's acceptance, with a cost model of the passes.
- `simulate.py OUT/*`: draft policies replayed through a cache of experts; `--reject real` uses the experts of drafts that
  were really refused. `traces.sh OUT DEST`: the routes in `ergo-store`'s format.
- The engine's own side is `ergo_draft` (llm/ergo/src/bin): `check` against a reference, `record` a model's answers with
  features, routes and drafts, `turns` to time draft policies alternately along one answer (the machine slows by a quarter
  in minutes: one policy after the other compares temperatures).
- `list-short.tsv`: every layer's intermediate rows of a short prompt; `list-parity.tsv`: four prompts for the engine's
  greedy parity, `long` over the 512-token window; `list-trace.tsv`, `list-big-trace*.tsv`: texts for routing traces.
