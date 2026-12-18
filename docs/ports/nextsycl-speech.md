# Eight speech engines from nextsycl

nextsycl's speech engines that nextcuda did not have, carried over on 2026-12-18: Voxtral 4B TTS, Fish Audio S2 Pro,
Gepard 1.1, FireRedTTS3, AuK, dots.tts, Ming-3.0-tts and Libra-TTS. Each engine's Rust is nextsycl's crate with its
names changed (nextsycl's crates and nextcuda's are the same design; the toolchain here has no `is_multiple_of`); each
engine's own kernels are CUDA ports of its SYCL file, with the same C names, arguments and arithmetic (Intel's sub-groups
of 16 are warps or half-warps here, its local memory shared memory, its command graphs captured CUDA graphs). The shared
kernels they call (the MiniMax Music engine's decode, Breeze's attention, Qwen3-TTS's codec and residuals, the diffusion
kernels) were already here with the same signatures (checked declaration by declaration).

## What came with them

| piece | where | why |
|---|---|---|
| `crates/speakerenc` + `kernels/audio/speakerenc/spk.cu` | CAM++ and ECAPA-TDNN, nextsycl's shared speaker encoders | FireRedTTS3, dots.tts and Ming-3's clones |
| `audio/libratts` | nextsycl's Qwen3-TTS crate carried whole; only its `libra-tts` architecture is registered | Libra is built on that crate's talker pieces, which have moved on from nextcuda's `audio/qwen3tts` (left as it is) |
| `nextcuda-tok`: `from_tekken`, `with_special` | Mistral's Tekken (tiktoken-style merges by the joined piece's rank); extra special tokens | Voxtral; FireRedTTS3 |
| `nextcuda-gguf::pth`: a checkpoint inside a tar, `Pth::names` | NeMo's `.nemo` is a tar holding `model_weights.ckpt` | Gepard's codec |
| `nextcuda-codec12hz`: `decode_bucketed`, `decode_from`, `stream_due` | the decoder's chunks at a few fixed lengths; decoding as frames come | Libra |
| `nextcuda-qwen3vl::hadamard` | the normalized Hadamard matrix (ConvRot) | AuK's int8 |
| `Speech::enrolled` (audio contract) | false everywhere here | the engines set it; nextcuda has no enrolment job, so no card says `enrolled` |

Not carried: nextsycl's contract methods `markup` (here a card's `annotations[].keep` does it) and `batch` (the server
here runs a model's requests one at a time; S2 Pro's batcher runs them as batches of one); Voxtral's and Libra's voice
enrolment (PyTorch XPU on nextsycl, experimental there).

## Checked on the RTX 5070 (2026-12-18)

The same sentence for each, heard back by Whisper large-v3-turbo on the same card; peak memory sampled by nvidia-smi
every 0.2 s; no Xid in the kernel log after any run.

| card | voice | peak | sound / time | heard |
|---|---|---|---|---|
| `voxtral-4b-tts` | preset neutral_female | 7.1 GiB | 9.0 s in 2.8 s (3.2x) | word for word |
| `s2-pro` | clone + transcript | 6.7 GiB | 8.0 s in 4.9 s (1.6x) | word for word; `[whisper]` performed (8 dB down), not read |
| `gepard` | preset tara_bay_area_f | 1.5 GiB | 6.9 s in 0.3 s (23x, the silo) | word for word |
| `gepard` | clone (no transcript) | 1.5 GiB | 7.5 s in 0.4 s | word for word |
| `fireredtts3` | clone + transcript | 5.0 GiB | 8.2 s in 2.9 s (2.8x) | word for word |
| `dots-tts` | clone + transcript | 8.1 GiB | 10.2 s in 3.8 s (2.7x) | word for word |
| `ming3-tts` | preset US_Emma | 3.2 GiB | 6.8 s in 1.5 s (4.5x) | word for word |
| `ming3-tts` | clone + transcript | 3.2 GiB | 6.4 s in 1.5 s | word for word |
| `libra-tts` | preset nina | 1.7 GiB | 7.7 s in 0.9 s (8.5x) | word for word |
| `libra-tts` | jon, style `sad`, `<sigh>` | - | 6.3 s in 0.7 s | word for word; the tag performed, not read |
| `auk`, `auk-int8` | - | - | refused at load: the guard asks 14.8 GiB, the card has 11.3 free | - |

Gepard's silo (`kernels/audio/gepard/silo/gps.cu`): the frame's step captured once as a CUDA graph; its take is
bit-identical to `NS_SILO=0`'s at 797 frames/s against 365. AuK's silo (`aks.cu`) is built (its int8 rows, convolution,
attention, fused norms) but AuK does not load on these cards, so it is not yet checked against `NS_SILO=0`.

## Left to do

- **AuK on a 12 GB card.** Its half card ran 12.5 GiB on Intel; int8 10.5 GiB there. The load's guard
  (`audio/auk/src/lib.rs`) neither counts int8's saving nor matches either measurement (it asks 14.8 GiB): measure the
  real peak here (or put the Qwen2.5-Omni Thinker on the second card) and size the guard from it.
- **The other silos** (FireRedTTS3 `frs`/`frd`/`frm`, dots.tts `dtss`/`dtsm`, Ming-3 `mgs`, Libra's Qwen3-TTS `q3s`):
  their engines run on the shared kernels without them; each is speed, checked against `NS_SILO=0` like Gepard's.
- **Stage checks against the reference.** The takes above are heard right; the engines' `audio check` stages (their
  reference dumps on nextsycl's side) were not run here.
