---
name: cuda-llm-tuning
description: Systematic methodology for detecting CUDA bottlenecks, eliminating register spills and runtime anti-patterns, and performance-tuning LLM inference engines across sm_86 (RTX 3060 / A5000) and sm_120 (RTX 5070) in nextcuda
---

# LLM CUDA Performance Detection & Tuning Methodology

Use this methodology whenever auditing, re-evaluating, or performance-tuning an LLM engine in `nextcuda`. It complements `skills/cuda-porting/SKILL.md` (contracts, silos, safety) and `docs/moe-decode-playbook.md` (MoE decode levers from llamAmpere).

Work in **waves**: eliminate obvious shared CUDA anti-patterns first (fixing all engines at once), then profile and tune individual engines from **newest architecture to oldest**, gating every change on accuracy and warm A/B benchmarks across both Ampere (`sm_86`) and Blackwell (`sm_120`).

---

## Phase 1: Static Audit (Zero GPU Time)

Run these static scans before profiling or editing kernels. They reliably uncover 10–50% regressions left behind during initial ports.

### 1.1 Register Spill & Occupancy Audit (`-Xptxas -v`)
Compile every target `.cu` with `-Xptxas -v` for **both** `sm_86` and `sm_120`:
```sh
nvcc -std=c++17 -O3 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_120,code=sm_120 \
  -Xcompiler -fPIC -Xptxas -v ... 2> build.log
grep -B2 -E "spill stores" build.log | grep -v "0 bytes spill stores"
```
**Red flags & fixes:**
- **Any spill > 0 bytes in decode matvec, attention, or MoE GEMM**: local memory traffic goes through L1/L2 and destroys memory-bound bandwidth.
  - *Pointer/array spills* (e.g. `xq[16]`, `xd[16]` in `inkling2/silo/mv.cu` or `q[32][2]` in `glm5next/glm.cu`): replace per-thread arrays indexed dynamically with a shared-memory table or inline address calculation (`row_dot<TY, TT, INDEXED>`).
  - *Oversized shared/register tiles* (e.g. `attn_tcv_k` `TCT=64` in `museglimmer/mg.cu`): shrink key tile `64 -> 32` to cut spills and double SM occupancy on both `sm_86` (99 KiB max opt-in smem) and `sm_120`.
  - *Over-live MMA fragments* (e.g. `mq_k` in `q35_tiles.cu`): stream `ldmatrix.x4` one K-group at a time, and chunk integer accumulator tiles (`ai[NC][4]` with `NC=8` at `J>=96`, `NC=4` at `J=32..64`) to drop `mq_k<*, 128>` from 48–104 B spills to 0 spills on `sm_86` (**+4–8%** on `IQ2_XXS`/`IQ3_XXS`/`IQ3_S`/`Q2_0` at 512 rows, 0 bit diffs).
  - *Never suppress unrolling blindly to chase small spills*: adding `#pragma unroll 1` to `mr_dev` (`J>=24`) or `Q8_0` `mq_k` (`J=64`) removes 4–24 B of stack spills but destroys software pipelining and regresses runtime by 6–38% on both `sm_86` and `sm_120`. Always gate every spill fix on dual-GPU (`sm_86` + `sm_120`) microbenchmarks.
- **Check both architectures**: `sm_86` and `sm_120` have different register allocators and shared memory caps (100 KiB vs 100+ KiB, different SM counts). A kernel with 0 spills on `sm_120` can spill 360 B on `sm_86`.
- **Beware spill-fix smem blowup on `sm_86`**: Never eliminate a small local-memory spill by adding a large shared-memory buffer if it cuts active blocks/SM (e.g., moving `st[5][CG][4]` to 32 KiB shared memory in `ling3/silo/q8mm.cu` removed 40 B spills but cut `sm_86` occupancy and regressed 4.9K `pp` by −7.8%, `130.5 -> 120.2 tok/s`). Conversely, in single-block-per-SM FlashAttention kernels (`glm5next/glm.cu` and `ling3/silo/attn.cu` `attend_many_k`), keep **64 heads/block (8 warps)** via opt-in dynamic shared memory (83–92 KiB ≤ 99 KiB on `sm_86`/`sm_120`) rather than shrinking to 32 heads/block, which doubles KV cache reads on long prompts.

### 1.2 Slow Math Audit (IEEE Subroutines Under Default `nvcc`)
`nextcuda` builds without `--use_fast_math` to preserve exact reductions. Consequently, plain `expf`, `powf`, `ldexpf`, and `tanhf` expand to heavy IEEE subroutines that eat ALU cycles and spike register counts.
```sh
grep -rnE "\b(expf|powf|ldexpf|tanhf|logf)\b" kernels/llm/
```
**Rules by site:**
- **UE4M3 / MXFP4 / NVFP4 dequant** (`nh_blocks.cuh`, `qw4.cu`, `ink.cu`): NEVER use `ldexpf` or `__constant__` tables indexed dynamically inside inner loops. Use branchless IEEE-754 exponent bit-packing for UE4M3 (`((e + 120u) << 23) | (m << 20)`, handling `e==0` subnormals and `0x7F` NaN->0 bit-exact) and register-only `__byte_perm` LUTs for 4-bit E2M1 levels.
- **Softmax, SiLU, Sigmoid, SwiGLU, SiTU, Softplus**: only use `__expf(x)` (or `ex2.approx.f32` with `x * log2(e)` inside FlashAttention inner loops) and `tanh.approx.f32` in **compute/SFU-bound** kernels where profiling proves a real speedup, and always verify `--top 8` KL < 0.002 afterward. On memory-bound or host-streamed MoE engines (`qwen4`, `deepseek41`, `glm5next`, `ling3`, `ergo`, `nemochonk`), replacing `expf` with `__expf` typically gives 0% speedup on `sm_86` while shifting greedy tokens — keep IEEE `expf` wherever there is no measured gain.
- **Keep IEEE `expf` in recurrent decay gates (SSM / DeltaNet) and MoE routers**: decay errors compound exponentially over thousands of prompt tokens, and tiny router-score perturbations can flip a borderline expert selection; both take negligible GPU time compared to matmuls and attention.
- **RoPE (`powf(base, -2*p/D)`)**: keep exact `powf(theta, -2.0f * (float)k / (float)n_rot)` in base kernels (especially shared kernels like `q35.cu` used by `qwen4` / `qwen35`). Rewriting `powf` to `expf((float)k * log_step)` introduces a 1–2 ULP frequency shift across 40+ layers that crosses downstream INT8 quantization boundaries (`Q6_DP4A` / `Q8_1`) and breaks bit-exactness for < 0.05% runtime difference. Using `sincosf(ang, &s, &c)` (or sharing `(cos, sin)` across heads via shared memory in `llama.cu`) is safe and bit-exact. Never use `__cosf`/`__sinf` at high positions (> 8K) where range reduction loses phase precision.
- **Preserve bit-exact host-matched math**: leave explicit `__fmul_rn` / `__fadd_rn` / Cephes polynomials untouched where exact cross-verify bit equality is required (see `docs/lessons.md`, `nc_act` in `nc.cu`).
- **Vectorized loads and row-count specialization**:
  - Replace scalar byte-by-byte weight loads in quantized decode matvecs (`Q6_K` `mv_load<14>` in `qw4.cu`) with 2-byte-aligned `uint32_t` loads (`ld32_2`, 5 `__ldg` loads vs 19 byte loads: -13.8% bit-exact).
  - In quantized FP16-MMA prompt GEMMs (`deepseek41/silo/pgemm.cu`, `inkling2/silo/pgemm.cu`), replace per-byte loads, local-memory LUT arrays (`m8[8]`), scalar `__int2half_rn`/`__float2half_rn` / `__half` shared stores, and scalar `uint32_t` smem fragment loads with `BK=64`, aligned `uint4`/`ld32_2` loads, register `__byte_perm` + bit-exact `PRMT+HADD2` `0x6400`/`0x6480` `u8/s8 -> half2` + `__hmul2` conversion, XOR-swizzled `uint4` shared stores, and `ldmatrix.m8n8.x4/x2` (**1.70x–1.84x `Q5_K`**, **1.29x–1.42x `Q8_0`** in DeepSeek-V4.1; **1.61x–1.84x `NVFP4`**, **1.92x–2.97x `Q8_0`** in Inkling-2-Mini for **+25.1%** 6.9K `pp` on RTX 5070 and **+5.7%** on PCIe-bound RTX 3060, 0 spills, 100% bit-exact). Apply the same `uint4` + `PRMT+HADD2` vectorization to weight-unpack kernels (`inkling2/silo/mv.cu` `unpack_k`: **9.88x–13.65x** on `sm_120`, **5.97x–9.53x** on `sm_86`, 0 stack frame).
  - Eliminate local-memory stack frames in small hot kernels: specialize compile-time per-lane register arrays (`qwen4/qw4.cu` `route_k<8>` for `E <= 256`: 128 B -> 0 B stack frame, **1.50x** on `sm_120`, **1.36x** on `sm_86`, 100% bit-exact) and replace dynamically indexed pass-by-value parameter struct arrays (`inkling2/silo/mv.cu` `rms_xq4_k` `p.x[m]` -> branch select: 128 B -> 0 B stack frame).
  - For strided recurrent state scans (`glm5next/glm.cu` `kda_scan_k`, shared by Ling-3.3 72L + GLM-5.3 45L), stage `[128][32]` state loads/stores through an XOR-swizzled 16 KiB shared tile (`c ^ (r >> 2) ^ (r & 3)`) so DRAM traffic becomes 100% coalesced 128-byte transactions with 0 bank conflicts (**1.26x–1.33x** at `T=1..6`, 0 spills, 100% bit-exact).
  - For strided multi-head FP16 key-scoring (`nemochonk/nc.cu` `idx_score_tiled4_k`, `H=4, D=128`), load 64 keys × 128 FP16s via coalesced `uint4` into zero-bank-conflict `kt[64][65]` shared memory and preserve exact `d = 0..127` accumulation order (**4.6×–11.8×** on `sm_120`, **10.3×–16.6×** on `sm_86`, 0 bit diffs).
  - For gated delta-product prompt & verify stages (`nemochonk/nc.cu`): use warp-per-head coalesced `float4` prep with adaptive block sizing (`2` warps/block for small `T` to fill SMs, `8` warps/block for large `T`: **2.6×–3.45×** at 4K), `BT=8` shared-memory tiled scan (`gdp_scan_tiled_k`: **1.20×–1.72×** at 4K, 96 blocks = exact 2 waves on 48-SM GPUs), and single-launch verify snapshot kernels (`conv_snap`/`gdp_scan_snap`) passing a direct `float* snap0` register pointer for `T=2` instead of a `SnapPtrs` array struct (avoids 56 B local-memory stack frame: **1.45×–7.44×** faster verify, 0 D2D copies, 0 bit diffs).
  - Replace multi-instruction bit-broadcast sign masks (`nh_blocks.cuh` `smask4`) with 2-instruction `((b & 15u) * 0x10204080u)` + `prmt.b32 %0, %1, 0, 0xba98` (**+1–12%** bit-exact across `IQ2_*`/`IQ3_XXS`), and vectorize stream-k fixup kernels (`mq_fixup_k`) with `float4` coalesced loads/stores and `min(ntiles, nb)` X blocks.
  - Never add unconditional `#pragma unroll` across multi-format templated loops (`mv_part<TY, R>`): an unroll that helps `Q6_K` can regress `Q8_0` (`R=8`) by +8.6% via register pressure. Always verify per-kernel timings in `nsys`.
  - Template decode MoE kernels on max rows `R` (`R in {1, 4, 8, 16}`, e.g. `qwen4/silo/decmoe.cu`) instead of hardcoding `kMaxRows = 16`, cutting registers (71 -> 40 at `T=1`) and shared memory (18 KiB -> 1.1 KiB) for -16.6% `gate_up_k` and -10.4% `down_k` (bit-exact).
  - **Narrow-K half-warp dispatch & sequential fused SwiGLU in `mmvq_ptrs` (`nemotronh/nh_iq.cu`)**:
    - When `n_in / 32 <= 16` (e.g. `ff = 512` MoE `down` projections in Qwen4, or `k_b`/`v_b` in latent attention), a 32-lane warp leaves 50% of its lanes idle. Dispatching `mmvq_ptrs_hw_k<T, 2>` (8 half-warps × 2 rows = 16 rows/block, `half_warp_sum` preserving exact lane `0..15` XOR tree order) is 100% bit-exact with 0 spills / 40 regs and cuts `Q4_K` `down` kernel time by **−36.4%** (median **1.78×** on RTX 5070, **1.42×** microbench on RTX 3060 `sm_86`).
    - When fusing `gate + up + SwiGLU` (`mmvq_ptrs_swiglu_k<T>`), run the `gate` reduction loop and `up` reduction loop **sequentially** rather than interleaved: interleaving two distant weight pointers (~570 KiB apart) spills registers on `IQ2_S` (`sm_120`) and thrashes PCIe read streams (`0.31x` with 1 host expert), whereas sequential loops keep **0 spills / 40 regs** across all formats on `sm_86`/`sm_120` and turn host-backed throughput into a **1.23x** win (plus 1.58×–1.80× median VRAM-hit latency on mixed `IQ2_XXS`/`IQ2_XS`/`IQ3_S` and −19.9% combined MoE kernel time on `UD-IQ4_XS`).
  - **Never use `__ldg()` on pointers that may address host-mapped PCIe memory (`cudaHostAllocMapped`)**: on Blackwell (`sm_120`), routing host-mapped `IQ4_XS` expert loads through the read-only texture cache regressed PCIe throughput by ~2×; plain global loads flow through L2 cleanly. Likewise, avoid in-kernel `wp` deduplication with `__syncthreads()` / early-exit blocks: on large-L2 GPUs (`sm_120`), duplicate experts already hit L2 and retiring duplicate CTAs starves concurrent PCIe requests in flight.

### 1.3 Host Launch & Driver Query Audit
```sh
grep -rnE "cudaGetDevice\b|cudaDeviceGetAttribute|cudaFuncSetAttribute" kernels/llm/
grep -rn "std::env::var" llm/ crates/
```
**Red flags & fixes:**
- **Per-launch `cudaGetDevice` / `cudaDeviceGetAttribute`**: cache `nsm[64]`, `major[64]`, `max_smem[64]` indexed by `g->dev & 63` (never assume single GPU!).
- **Uncached `cudaFuncSetAttribute`**: calling it on every launch adds driver overhead and breaks CUDA graph capture. Guard with `static bool set[64] = {};` (or `static size_t set[64] = {};` when dynamic smem grows with context).
- **Hot-path `std::env::var` in Rust**: cache with `OnceLock` at load/first-call instead of querying the OS environment every layer/token.
- **Device resource leaks**: verify `ns_gpu_close` synchronizes and destroys all aux streams/events, and Rust engines implement `Drop` for any cached CUDA graphs (`ns_graph_free`).

### 1.4 Format Coverage & Default Fast-Path Audit
Compare the GGUF quant types present in real model files (especially GSQ-RCO mixed quants: `Q2_0`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `NVFP4`, `MXFP4`) against every fast path's `switch` / `supported()` predicate:
- Any missing type silently falls back to slow scalar dequant + cuBLAS or single-row `dp4a` (e.g., `Q2_0`, `IQ1_S`, and `IQ1_M` accounted for 14.4% of GPU kernel time in Muse Glimmer 1.5 `IQ2_S` before adding them to `q35_tiles.cu` `mr_k`/`v1_k`/`mq_k`).
- Ensure bit-exact shared fast paths (e.g. `q35_tiles.cu` `k2::opts() = 119` for `mr_k`/`v1_k`/wave-spread) are enabled by default for all engines, not gated behind a call only one engine makes.
- Audit silo `variants/` for architecture-agnostic fast paths locked behind narrow `cc_min`/`cc_max` guards: e.g., `qwen4/silo/moe.cu` (`ns_qw4s_gguf_moe`, standard `cp.async`/`ldmatrix`/`mma.m16n8k16`) was originally restricted to `lovelace` (`cc=89`), starving `sm_86` (+34.1% on RTX 3060 6.4K `pp`) and `sm_120` (+14–17% on RTX 5070 6.4K `pp`); similarly, `nemochonk/silo/xmv.cu` `xmv_narrow_k` (bit-exact 4 rows/warp for `cols <= 1024`) was restricted to `ampere-laptop-16g`.
- **PCIe-aware MoE prompt batching threshold**: when a model's experts spill to host RAM over PCIe (`qwen4` `moe_grouped`), compute the `small`/`big` split **after** staging so on-GPU (`resident || staged`) and PCIe host experts are distinguished. Keep `GROUP = 8` for VRAM/staged experts (where `deq_k` + FP16 GEMM moves ~14 MB vs `1.67 * m` MB), and drop to `GROUP_HOST = 2` for PCIe host experts on prompt chunks (`t >= 256`) when the grouped silo GEMM is active so multi-row host experts are read over PCIe once instead of 2–7× (+10.1% A5000 4.8K `pp`, +11.3% RTX 5070 6.4K `pp`, while keeping short-prompt & decode passes bit-identical to `GROUP = 8`). Note: always microbenchmark before adding smem staging to dequant kernels (`deq_k` already hits 80–90% of DRAM peak via L2 write-combining).

---

## Phase 2: Empirical Profiling (Find Where Time Actually Goes)

Never guess the bottleneck — measure both **prompt** and **decode** separately.

### 2.1 On `brainiac-nvidia` (RTX 5070 + RTX 3060, `nsys` available)
Capture a kernel summary under the GPU lock (`flock -w 120 /tmp/ds2run.lock`):
```sh
nsys profile --trace=cuda --force-overwrite=true -o /tmp/prof \
  NEXTCUDA_LIB=/tmp/nc-perf-dist/libnextcuda-llm.so NS_SILO_DIR=/tmp/nc-perf-dist/silo \
  /tmp/nc-perf-dist/nextcuda llm generate <model.gguf> --ctx 8192 --max 1 --temp 0 --prompt-file /tmp/nc-prompt-4k.txt
nsys stats --force-export=true -r cuda_gpu_kern_sum /tmp/prof.nsys-rep
```
Sort by `% Time` and attack the top 3 kernels first:
- **Prompt > 10% in scalar attention (`attn_part_k`)**: replace with FP16 tensor-core FlashAttention (`mma.m16n8k16.f32.f16` + `ex2.approx.f32`, online softmax).
- **Prompt > 10% in per-expert dequant + cuBLAS MoE**: replace with a grouped tensor-core MoE GEMM (`pgemm.cu`: `BK=64`, vectorized `uint4` loads, XOR-swizzled `ldmatrix.m8n8.x4`, 4 blocks/SM, on-the-fly block decode).
- **Prompt > 5% in `gemv_f32` (e.g. MoE router `[T, C] x [E, C]^T`)**: add a custom register-tiled FP32 GEMM (`64x64x16`, 4x4 thread tile) for `T >= 16`. **Do NOT open cuBLAS** from shared kernels used by engines with `CUDA_MODULE_LOADING=LAZY` unless that engine already uses cuBLAS.
- **Prompt > 5% in SSM / DeltaNet scan**: vectorize shared-memory loads/stores (`float4`) and coalesce output writes across warps.

### 2.2 On `deepthought` (RTX A5000 Laptop `sm_86`, NO `nsys`/CUPTI)
Never run `nsys`/`ncu`/CUPTI on `deepthought`. Use built-in GPU event profiling (`NS_PROFILE=gpu` + engine-specific `NS_*_TIME=gpu` / `NS_*_PROFILE=1`) and standalone microbenchmarks (`dlopen`ing the `.so` at `T = 1, 2, 4, 8, 64, 512`), plus the methodology in `docs/moe-decode-playbook.md`.

### 2.3 Decode Checklist (Per Engine)
1. **Host time vs GPU time**: if launching kernels costs > 0.5 ms/token, add **static CUDA graph replay** (`ns_capture_begin` / `ns_graph_launch`) with device-side position (`pos_dev`) and bucketed split counts.
   - *Critical rule*: destroy any superseded `cudaGraphExec_t` **before** calling `cudaStreamBeginCapture` (destroying inside capture triggers `cudaErrorStreamCaptureInvalidated`).
   - *Critical rule*: bound the graph cache (key without unbounded context length; update or evict).
2. **GPU argmax / sampling**: never copy full `[vocab]` logits back to host on greedy or device-sampled decode.
3. **Coalesced decode attention**: ensure threads read contiguous `d` (head dim) with `float4`/`uint4`, not strided per-key loops, and split KV length across SMs (flash decoding) whenever `T * Hkv < 2 * NSM`.
4. **Verify-width efficiency (`T = 2..8`)**: for every speculative engine (MTP / DFlash / DSpark / DSpine), time `T = 1, 2, 4, 8`. If `T = 4` takes > 1.3x `T = 1`, weights are being re-read per row — move to tensor-core `mma.m16n8k32.s8` (`mr_k` / `ait*_mma_k`).
5. **Drafter & Prompt-Lookup ("Echoes") Checklist**:
   - **Never read back full draft logits to CPU**: always use GPU `argmax` inside drafter loops (e.g. `ling3/src/draft.rs` — eliminates 628 KB/token PCIe D2H copy + 157K-float CPU scan).
   - **Reuse quantized activations across drafter projections**: pass already-quantized `Q8_1` buffers (`Some(&a)`) into `mm` whenever multiple projections share the same normalized input.
   - **Direct shortlisted `draft_head` gather+quantize**: avoid building a compact `Q4_0` draft head via identity-row matmuls (`qwen4` `draft_head_q4_0_k` reads ~230 MB once vs 138 GB: `0.63 s -> 0.01 s`, bit-exact).
   - **O(1) bigram-hash prompt-lookup echoes (`echo.rs`)**: replace O(H) linear suffix scans with Sneo O(1) bigram-hash voting, default ON alongside 1-draft drafters (off by default when `NS_QW4_DRAFTS > 1` where multi-draft MTP already saturates), and support standalone mode (`NS_QW4_ECHO=1` with `NS_QW4_DRAFTS=0` — zero MTP weights/KV cache, +29% to +106% on code-edit/quoting workloads, 100% bit-exact). **Critical VRAM rule on hybrid MoE engines**: never pre-allocate extra multi-row recurrent rollback snapshots (e.g. 3 × 60 MiB = 180 MiB of DeltaNet state) out of the VRAM expert budget — carve transient echo snapshots from the idle prompt arena under the pass+rollback work lock (`0` expert slots lost, `0%` prompt/non-echo slowdown).

---

## Phase 3: Correctness & Verification Gates (Mandatory Before Commit)

Every optimization MUST pass all four gates:

1. **Bit-exactness or KL Divergence (`--top 8`)**:
   - For schedule/spill/cache/graph optimizations: **100% bit-exact** text and `0.000000` max logprob diff against baseline.
   - For fast-math (`__expf`, `ex2.approx`, `tanh.approx`) or FP16 TC paths: run `llm generate ... --max 16 --temp 0 --top 8` on OLD vs NEW and verify **top-1 token match** and **mean KL < 0.002** (target < 0.0008).
   - For speculative engines: run `llm spec-check` and confirm **0.00000 max diff** (0/N top-1 diffs) between verify rows and single-row decode.
2. **Warm A/B Benchmarks (Same Lock, Same Prompt, Same Binary/Flags)**:
   - Always test BOTH short prompt (~70–200 tok) and long prompt (~4K–6K tok) so regressions in small-T heuristics or long-context attention are caught.
   - Always test against the unmodified production/base build in the same session under `flock`, alternating `B -> N -> B -> N`.
   - On disk/page-cache-sensitive models larger than host RAM (e.g. 45 GB Qwen4 `.basalt` on 31 GB RAM where n-gram table reads swing wall-clock ±25%), always confirm GPU kernel speedups directly with `nsys stats -r cuda_gpu_kern_sum` (or `NS_PROFILE=gpu`) alongside wall-clock runs.
   - Never overwrite the live `:8000` service's libraries; stage into `/tmp/nc-perf-dist/` and invoke with `NEXTCUDA_LIB=... NS_SILO_DIR=...`.
3. **Dual-Architecture Verification (`sm_86` + `sm_120`)**:
   - Verify on `brainiac-nvidia` (RTX 5070 `sm_120` + RTX 3060 `sm_86`, single-GPU and split-GPU) AND coordinate A5000 (`sm_86`, 16 GB) verification on `deepthought` via `git bundle` + agentbus.
4. **Workspace & Merge Gate**:
   - Run full `cargo test --workspace --no-fail-fast` in the `localhost/nextcuda-toolchain` container (catches missing `docs/environment.md` rows, architecture rule violations, and unit tests).
   - Run `NS_GATE_HOST=brainiac-nvidia tooling/gate.sh <base> <head> llm/<engine>...` for every touched engine.
   - Check `journalctl -k -b | grep -ci xid` for zero new GPU Xids.
