# Lessons learned

- **CUDA's GPU numbers are not nvidia-smi's.** CUDA puts the fastest card first; `CUDA_DEVICE_ORDER=PCI_BUS_ID` makes
  card 0 the one nvidia-smi calls 0. The program sets it before any CUDA call.
- **The step is not the PCIe link.** Keeping the 7.3 GB transformer resident on the 5070 gave the same 1.27 s/step as
  streaming it: the time is in the matmuls and attention, so that is where the silo goes.
- **A community GGUF is a converter's choice.** One stores `img_in.weight` as [1024, 256] for [4096, 64]; the loader
  takes the model's hidden size from it and refuses the file. A shape fix in a copy is the right size of answer.
- **The first picture pays the page-in.** The first graph after a load streams the weights from disk to host memory
  (30-45 s for a 13 GB model); the second picture does not.

- **Two cards are a pipeline, not a relay.** Splitting the layers only adds the cards' times; the speed came from the
  first card starting the next chunk while the second finishes this one - and from nothing on the host waiting.
- **A launch queue fills.** One host thread feeding two cards a thousand kernels each blocks in `cudaLaunchKernel`
  (nsys showed 0.17 ms a launch); graphs, one a stage, fixed it.
- **Measure the other runtime, kernel by kernel.** nsys on llama.cpp showed its per-card kernels were not much faster -
  the cards overlapped - and, for decode, that its matrix-vector products were.

- **A read-aloud that repeats is a queue that ran dry.** Open WebUI ends playback when its next sentence is late; the
  speech model was being swapped out for the chat model's title and tag requests. Fit them side by side.
- **Score a voice with ears you trust.** Whisper against the text, the port against its reference package on the
  same lines: the same error rate - the trouble was the mode (continuing a recording) and the symbols, not the port.
- **A cache needs a floor, not just a budget.** Checkpoints of forms the engine no longer makes filled the drive; the
  cache now drops them at start and keeps 8 GiB of its drive free.

- **The same sum, the same bits, only if nothing fuses it.** The decode products' row sum was written with plain `*` and
  `+`; the compiler fused them into FMAs differently in the one-column and the two-column kernel shapes the 3060 takes,
  so a verify row differed from its one-row pass in the last bits - rarely visible, then carried on through the
  states (Qwen3.8 and the looped engine at the card's split, layers 0-22 on the 3060). Every step `__fmul_rn` /
  `__fmaf_rn` / `__fadd_rn` (never fused) made them equal; `llm spec-check` at NS_SPLIT=23 is now a gate run.

- **Always compile with `-Xptxas -v` on both `sm_86` and `sm_120` before touching algorithms.** Local-memory spills
  (40-360 B per thread) silently wreck decode bandwidth and tensor-core occupancy, and often appear only on `sm_86`
  even when `sm_120` looks clean (or vice versa). Common causes in LLM kernels: per-thread pointer/register arrays
  (`xq[16]`, `q[32][2]`), oversized key tiles (`TCT=64` vs `32`), or keeping all `ldmatrix` fragments live across
  multiple K-substeps instead of streaming one group at a time.
- **Never call `cudaGetDevice`, `cudaDeviceGetAttribute`, or `cudaFuncSetAttribute` in a launch path.** Every uncached
  driver query adds host overhead per matmul and breaks CUDA graph capture; cache per-device arrays (`[64]`) indexed
  by `g->dev`. Likewise, static `bool` guards for `cudaFuncSetAttribute` must be per-device `[64]` on multi-GPU boxes.
- **Check `expf`, `powf`, `ldexpf`, and `tanhf` in hot loops.** `nvcc` without `--use_fast_math` emits full IEEE
  subroutines (tens of instructions and extra registers) for `expf`/`ldexpf`/`powf`/`tanhf`. In FlashAttention
  softmax, SiLU/sigmoid/SiTU, and UE4M3/MXFP4 dequant, `__expf` / `ex2.approx.f32`, `tanh.approx.f32`, branchless
  IEEE bit-packing for UE4M3, and `__byte_perm` LUTs for MXFP4/NVFP4 eliminate both compute stalls and register
  pressure with KL < 0.0005. Keep FP32/FP64 precision for RoPE angle exponents (`expf`/`sincosf`, precomputed in shared
  memory across heads).
- **Profile prompt bottlenecks with `nsys` before guessing — a "tiny" F32 router can take 16% of prompt time.** On
  Cascade-3 (6,333-token prompt), a naive 16-block `gemv_f32_k` on the `[1024, 2688] x [128, 2688]^T` MoE router took
  306 ms (16.1% of total prompt time). Replacing it with a custom register-tiled 64x64x16 `gemm_f32_k` (without
  opening cuBLAS, respecting `CUDA_MODULE_LOADING=LAZY`) plus a `BK=64` `ldmatrix` grouped MoE GEMM doubled Cascade-3
  prompt throughput (1,414 -> 2,836 tok/s NVFP4, 1,184 -> 2,575 tok/s Q4_K_S).
- **When destroying a superseded CUDA graph exec, do it *before* `cudaStreamBeginCapture`.** Calling
  `cudaGraphExecDestroy` inside an active stream capture invalidates the capture (`cudaErrorStreamCaptureInvalidated`)
  on the very first shape/split change.
- **Don't leave bit-exact fast paths gated off for other engines.** Shared kernels like `q35_tiles.cu` had `k2::opts()`
  defaulting to `0` while only one engine (`museglimmer`) enabled `mr_k`/`v1_k`/wave-spread (`119`), leaving Qwen3.8,
  Looped Qwen3.8, Qwen4, and Llama on slower paths. Default bit-exact fast paths on (with an env override), and keep
  every quant type (`Q2_0`, `IQ1_S`, `IQ1_M`, `Q2_K`, `Q3_K`, `IQ2_XS`, `IQ2_XXS`, `IQ2_S`) registered across all tile/verify kernels.
- **Only use `__expf` where profiling proves a gain; keep `sm_86` output-neutral otherwise.** On memory-bound and
  host-streamed MoEs (`qwen4`, `deepseek41`, `glm5next`, `ling3`, `ergo`, `nemochonk`), replacing `expf` with `__expf`
  gave 0% speedup on the A5000 (`sm_86`) while shifting greedy tokens. Keep IEEE `expf`/`powf` everywhere it does not
  measurably speed up the kernel, and separate GPU kernel timing (`nsys` / `NS_PROFILE=gpu`) from page-cache wall-clock
  variance on host-backed models.
- **Specialize decode MoE kernels by row count `R` and verify templated unrolls per-kernel in `nsys`.** Hardcoding
  `kMaxRows = 16` in `qwen4/silo/decmoe.cu` wasted registers (71 vs 40) and shared memory (18 KiB vs 1.1 KiB) for
  `T = 1..4`; templating `R in {1, 4, 8, 16}` sped up `gate_up_k` by 16.6% and `down_k` by 10.4% bit-exact. Conversely,
  an unconditional `#pragma unroll 4` in `mv_part<TY, R>` helped `Q6_K` but regressed `Q8_0` (`R=8`) by +8.6% until
  caught by `nsys` — vectorizing `Q6_K` with `ld32_2` gave -13.8% with 0% `Q8_0` regression.
  See `skills/cuda-llm-tuning/SKILL.md` for the full systematic detection and tuning methodology.
