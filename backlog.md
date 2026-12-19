# Backlog

Known work that is not going to be done right away. An entry stays here until it is done; a test that is waived
for an entry names it (`cli/nextcuda/tests/architecture.rs` reads this file).

## Waived tests

- **`kernels/llm/qwen4/silo/variants/lovelace`: no gate baseline (2026-12-18).** The variant (b0f15a5: Ada
  Lovelace, compute capability 8.9, 12 GB or less) was measured on the RTX 3500 Ada laptop under Windows; no
  Linux box here has an Ada card. `every_silo_variant_has_a_gate_baseline_on_a_card_it_matches` skips it while
  this entry is here. To close it, on that laptop: `NS_GATE_HOST=local NS_GATE_RECORD=1 tooling/gate.sh HEAD HEAD
  llm/qwen4`, commit `tooling/gate-baselines.json`, delete this entry and the test's waiver.

## Speech engines from nextsycl (docs/ports/nextsycl-speech.md)

- **AuK on a 12 GB card.** Its load guard asks 14.8 GiB and the 5070 has 11.3 free; the guard does not count
  int8's saving (10.5 GiB on Intel). Measure the real peak here, or put the Qwen2.5-Omni Thinker on the second
  card, and size the guard from it. Then check `aks.cu` against `NS_SILO=0`.
- **The other silos:** FireRedTTS3 (`frs`/`frd`/`frm`), dots.tts (`dtss`/`dtsm`), Ming-3 (`mgs`), Libra's
  Qwen3-TTS (`q3s`). Speed only; each checked against `NS_SILO=0` as Gepard's was.
- **Stage checks against the reference:** run each engine's `audio check` against nextsycl's reference dumps.
