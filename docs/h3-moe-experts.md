# H3 MoE experts (Agnes shared expert + 8 routed)

Status: implemented and run on brainiac-nvidia (5070 + 3060) with the real PRISM base and experts files: a clip is generated
(see "Measured" at the end). The sections below the measurements were written before the first GPU run; where they differ, "Measured" wins.

Source: Winnougan/MiniMax-H3-MoE-Experts (the files; licence "other") and the ComfyUI node pack Winnougan/ComfyUI-H3-MoE
(`h3_moe_apply.py`, `h3_moe_build.py`, `h3_moe_convert.py`; the reference read here, not run). The partition, router and
rank-64 LoRA are Agnes-AI's (Apache-2.0); the files are derived works of MiniMax-H3 and of each community finetune, so
each file's use is subject to those licences too.

## What it is

In blocks 15..34 (20 of 50) the dense FFN (`fc1` [28672, 5376] gate+up, `fc2` [5376, 14336], 14,336 neurons) is replaced by

    mlp(h) = shared(h) + experts[argmax(h . router^T)](h)

`h` is the block's normalized, modulated MLP input (what `fc1` took); top-1, no probability weighting; the result goes
through the same `gate_m` as before. `shared` is 3,072 neurons, each of the 8 `experts` 6,144 (so 9,216 of 14,336 active).
An expert is the dense SwiGLU over a neuron slice: fc1 rows `[ids ; ffn + ids]`, fc2 columns `ids`. The published file
already holds the experts as int8 ConvRot (Hadamard group 256, one scale a row) with the trained rank-64 LoRA merged in,
and the router (float32 [8, 5376]) - nothing but the file is needed to run (`init.json` and `step-60.safetensors` are only
inputs of the builder).

Checked against the real files without downloading them (HTTP range reads of the headers): 1,100 tensors, 20 blocks x
(9 experts x 6 tensors + 1 router), `I8` weights, `F32` [rows, 1] scales, 72-byte `U8` `comfy_quant` records, metadata
`h3_moe=shared_e8t1, layers=15-34, hidden=5376, shared_width=3072, private_width=6144, num_experts=8, convrot_groupsize=256,
base_file=<the dense file's name>`. Data is 843,053,328 bytes a block (16,861,190,240 B a file, 15.7 GiB).
The Hugging Face repo lists seven experts files (the README lists five); `init.json` is 27 MB, `step-60.safetensors` 651 MB.

## How the engine runs it

* **Loading** (`dit::Blocks`): `Config::moe = Some((15, 34))` makes those blocks load without `mlp.fc1/fc2` (the dense FFN
  is dead weight there: -4.3 GiB of the int8 denoiser). Everything else, the split over the two cards included, is as before.
* **Experts** (`moe::Moe`): each MoE block's experts are one buffer (`BlockLayout`: 9 experts' weights and scales, then the
  router, 256-byte aligned - the file packs them 8 apart, which the int8 product may not like), 0.785 GiB. A card keeps as
  many blocks' buffers resident as it has room for after two staging buffers; the rest wait in pinned host memory and are
  copied over (`nsd_upload`, the copy queue) one block ahead of use, hidden behind the previous block's work. The host copies
  survive `Engine::release` (a split engine releases the blocks for every text encode), so the 15.7 GiB are read once.
* **Forward** (`Moe::mlp`, per block, on the block's card, using the scratch buffers idle in the MLP half): shared expert
  into `proj`; `nsd_moe_route` (argmax of x . router, float32) -> choices read back (4 bytes a token; this is also the sync that
  frees the staging buffers) -> stable counting sort on the host -> `nsd_moe_gather_rows` (tokens grouped by expert) -> each
  expert's int8 GEMMs on its contiguous slice (the existing `nsd_int8_linear` with group 256, `nsd_swiglu`) ->
  `nsd_moe_scatter_add_rows` into `proj`. Routing skips the reference's `F.normalize` (a positive scale does not move the
  argmax).
* **LoRAs** on the FFN of blocks 15..34 do not apply (the job logs how many of a LoRA's layers that is); attention LoRAs do.

## Selecting an experts file

Per load, not per request (it changes what the denoiser is):

* model-card role `moe-experts` (a `files:` entry like the others; `ROLES` in `video/h3`), or
* engine option `--opt-moe-experts FILE` (`H3_MOE_EXPERTS`), which wins;
* `moe-force` (`H3_MOE_FORCE=1`) and `moe-resident N` (`H3_MOE_RESIDENT`, cap on resident blocks; 0 streams all, for trying it).

Validation at engine load (`ExpertsFile::open`, `check_base`), before any weight is read: kind (`shared_e8t1`), run of
blocks, every tensor present with the right type and shape, every record int8 ConvRot group 256; against the denoiser:
hidden width, block count, FFN width, and **the file's own `base_file` name against the denoiser's file name** (an error
unless `moe-force`: an experts file works only with the base it was cut from, and nothing in it can prove more than the
name; a file with no `base_file` only gets a note). Because the name is the check, a GGUF (Q4_K_M/Q6_K) of the same finetune
fails it too: the experts are int8 whichever form the attention is in (the loader allows it: the dense-FFN path is the only
part that differs), so this runs with `moe-force`, quality untested.

No new HTTP surface: nothing public changes (`video.generate` keeps its body); the option rides the existing engine-options
list (`OPTIONS` in `video/h3`), so wherever the engines' options are listed it appears. If the user wants a per-model status (is it MoE, resident/streamed) the
rigid-structure rule means a new method (e.g. `video.engines` gaining fields, or `video.moe_status`), not a changed shape.

## Memory (brainiac: 5070 12 GB + 3060 12 GB; reserve 2 GiB a card)

int8 denoiser today: 19.5 GiB over two cards, "nothing is streamed" - it fits with ~1 GiB slack.
With MoE: dense part 19.5 - 4.3 = 15.2 GiB (attention + dense FFN of blocks 0..14, 35..49), experts 15.7 GiB.
Free beside the denoiser ~ 2 x 12 x 0.94 - 15.2 - 2 x 2 reserve = ~3.4 GiB, so **~2 staging buffers (1.6 GiB) and a couple of resident
blocks; the other ~16-18 blocks stream every step** (~13-14 GiB over PCIe a step: ~0.5-1 s at 14-25 GB/s, hidden behind
compute only when a block's attention + MLP takes longer than its copy - at the usual 8-20k tokens it should, but this is
unmeasured). Host: 15.7 GiB pinned minus the resident blocks - the "~17 GB system RAM" of the README - on top of the text
encoder's own pinned copy (`te-pin`, default on); pinned memory cannot be paged out. A Q4_K_M base would leave 8 GiB free
and about eight resident blocks.

## Build (not ported; why)

`h3_moe_convert.py` needs, per block: the base's FFN dequantized (int8 ConvRot is simple; w3a8-w6a8 and INT4 bases go
through `comfy_kitchen`), the init.json neuron gather, the rank-64 LoRA merged per expert, and requantized. Ported here: the
primitives that are the same on any base (`quantize_rows` / `dequantize_rows` in the ConvRot form, `gather_expert`,
`write_safetensors`, the layout, all tested). Missing: the LoRA merge (step-60's keys are `blocks.N.mlp.experts.E.fcK.lora_{A,B}.default.weight`,
BF16, scale alpha/r = 1.0; the router is in the same file) and the file's assembly - about 150 lines more, plus ~1 minute a
block on CPU. Not needed to run any published file; worth doing only to cut experts from a finetune the author has not
published. The ComfyUI builder works for that today (its output is the same file).

## What is tested

Host, no big files (`cargo test -p nextcuda-h3 --lib moe`, 11 tests, ~20 s):
* the grouped MoE forward (router, counting sort, per-expert GEMMs, scatter-add) equals the dense FFN restricted to the shared +
  chosen neuron sets, computed straight from the dense weights with no expert tensors (rel err < 1e-4);
* the int8 version (weights quantized as the files hold them, activations through the kernel's rotate-and-quantize reference)
  stays within quantization of it (rel < 0.06, cosine > 0.998);
* quantize/dequantize round trip, the gather definition, the route plan, router ties and normalization-equivalence;
* the file: a synthetic experts file in the published layout opens and its block reads into the layout; bad kind, metadata
  disagreeing with tensors, a missing tensor, a non-ConvRot record, a wrong shape, a dense file are refused; the base check
  (name, width, blocks, FFN, forced, no `base_file`); the layout's size against the real files' block size;
* the residency planner.

**Not tested** (needs the GPU box): the three CUDA kernels (written, never compiled - no `nvcc` here, run `./kernels/build.sh`),
`Moe::load` / `begin` / `mlp` (the device code: pinned reads, staging, uploads, the two syncs), the engine wiring end to end,
and the real files (no download was made). First checks to run: `check-block` compares with a dense reference dump, so it would drift with experts on; run `bench-blocks` with an experts file for speed, and compare a clip's frames with and without it.

## Open questions

1. **Licence** ("other"): Agnes Apache-2.0 + MiniMax's community licence (territory limits) + each finetune's. May nextcuda
   pull and host these (a model card with a pinned SHA-256 like the others)? A card needs the experts file *and* the matching
   base, and the base finetunes (Singularity x 10Eros-Max PRISM etc.) are not in `model-cards/` - which base file is canonical?
2. **Which base**: the best file is built from "Singularity x 10Eros-Max PRISM int8", whose attention would be the denoiser here
   (19.5 GiB int8 file, then the MoE form needs the streaming above). Or force the experts onto the Q4_K_M card (untested).
3. **RAM on brainiac**: 15.7 GiB pinned for streaming plus the text encoder's pinned copy: is that affordable? A file-backed
   staging mode (read a block from the page cache / NVMe into two small pinned buffers on a thread) would cap it at ~1.6 GiB at
   the cost of the disk's bandwidth; not built.
4. **Speed**: no benchmark exists (README says so). The claim is 9,216 of 14,336 neurons, but with ~80% of the experts streamed the
   step is likely bound by PCIe, not by compute, on this box: a MoE clip may well be slower than the dense one. Measure before
   advertising it.
5. **Quality**: the router and LoRA were trained on the original FL2VA FFN; the README warns merged/finetuned bases may show
   artifacts. Whether to expose it as a model (`minimax-h3-moe-...`) or only as an engine option is a product decision.
6. Route readback costs one sync a MoE block (20 a step); a device-side sort would remove it (more kernel work).
7. `quantize_rows` is exact for the file's own format; the int8 GEMM's activation rotation/quantization are the existing
   kernel's, so the device numbers should match `reference::int8_linear` as the dense path does - unverified for the new
   shapes (n = 12288 / 6144 outputs, k = 6144 inputs).

## Measured (brainiac-nvidia, 2026-12-02, release build of this branch, scratch install)

* Kernels compile (sm_86 + sm_120) and the three of them plus the whole device forward (resident and streamed) match the host
  reference in the GPU unit test; the real experts file opens and validates; a **real 384x288 clip** (1.6 s, 4 steps, prompt
  "a red fox walking through a snowy forest at dawn") renders a coherent picture and sound (a frame is in the report).
* The dense PRISM int8 base does **not** fit the two cards (18.0 GiB of blocks; "block 48 has no card"): with the experts' FFN
  left out it is 13.4 GiB, so the MoE form is the only way this base runs here.
* **The 3060 sits on PCIe x1: 1.6 GB/s host to card, the 5070 28.9.** Streaming over both cards made a step 7.2 s. The engine now
  measures each card's rate (`Device::upload_rate`) and, when one is under half the best, `moe::place` puts the blocks that run
  experts on the fast card (streamed there) and the dense blocks on the slow one, which also keeps a few MoE blocks whole
  (resident): 18 blocks streamed on the 5070, 2 resident on the 3060, **a step 1.5 s** (1,441 tokens).
* Memory per card (counted): 5070 8.5 GiB of 10.8, 3060 8.3 of 10.9, with two 0.79 GiB staging buffers on the 5070;
  headroom beside the blocks ~2.7 / 3.1 GiB. Host: RAM used peaked at 18 GiB of 31 (13 GiB available at the low point):
  15.7 GiB pinned experts less the 2 resident blocks, plus the text encoder.
* Block timing (`bench-blocks`, first-card blocks, experts streamed at 29 GB/s): 2,048 tokens 31 ms per MoE block against 18 ms
  dense (streaming-bound: 0.79 GiB / 29 GB/s = 27 ms); 8,000 tokens 164 ms for both (attention is 123 ms of it - the copy
  hides entirely); 12,000 tokens 373 ms a block.
* Headroom: two staging buffers leave room for ~11k tokens beside the 2 GiB reserve; `--opt-reserve-gib 3` (one buffer) runs
  12,000; 16,500 does not fit either way (the int8 product's activation copy). `bench-blocks --tokens N` used to ignore N (the
  CLI writes numbers as floats and the job read integers only: it always ran its default 16,500, which is what overran the
  card); fixed. `bench-blocks` on a split model now times the first card's blocks.
* Also fixed on the way: the dense placement counted `cap - used`, not the card's real free memory (another process's memory
  was not seen: the live service holds ~1.9 GiB on the 5070 at times); and the text refiner now runs int8 ConvRot matrices
  (this finetune's file stores them so; before, `generate` failed on it dense or not).
* Host-RAM guard (nextsycl's rule): the experts' pinned copies must leave 8 GiB of MemAvailable (or the cgroup limit) free, else
  the load fails with the reason before pinning anything.
* Not measured: a dense baseline (does not fit), clip quality against dense, longer clips, the studio under load.

## On one 16 GB card (`minimax-h3-moe`, "Agnes H3 (INT8)")

The experts file cut from the FL2VA int8 denoiser (`h3_moe_minimax_h3_fl2va_pruned_int8.safetensors`) runs on one card: the
experts stream from pinned host memory through two staging buffers (none stay on the card), beside as many of the blocks as
fit. It is another model than `minimax-h3`, not a faster copy of it. Not with pi-H3's adapter or MPEG-Diffusion.

Measured on the RTX A5000 Laptop, 5 s clips, 15 steps, the whole clip with the engine loaded:

| Clip | Whole clip | Per step | Card peak |
|---|---|---|---|
| 832x480, from text | 245.0 s | 13.9 s | 14.1 GiB |
| 768x576, a first and a last frame | 318.1 s | 18.2 s | 12.6 GiB |

`minimax-h3` takes 249.0 s at 832x480 with another prompt ([ports/minimax-h3.md](ports/minimax-h3.md)).

Checked: the clip's ends match the given first and last frame at 34.1 and 37.1 dB (a wrong picture: 14.2 dB). Against our own
float64 arithmetic on a small clip (966 tokens; blocks 15, 25 and 34 of 15-34): every token goes to the same expert, and the
experts' output agrees to 0.9% at worst, under the 1.2-1.4% that rounding the activations to int8 causes by itself. The dense
FFN on the same input differs from the experts by 32-47%. No reference run of the experts exists to compare with.
Pictures were viewed as stills; the sound was not judged by ear.
