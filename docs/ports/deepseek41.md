# DeepSeek-V4.1-Flash-1214 (`deepseek41`) on nextcuda: forward-pass specification

Written before the port, from code. Sources: llama.cpp at a10292098 (`/var/home/maxfridbe/src/llama.cpp`, written L/
below), the GGUF headers dumped in `~/models/nextcuda/dsv41-iq2/work/hdr-0000{1..7}.txt` and `hdr-dspark.txt`, and this
repo (written N/). File: AtomicChat `DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K` (7 shards, 1,043 tensors,
`general.file_type` 19), with the DSpark drafter `DeepSeek-V4.1-Flash-1214-DSpark.gguf` (arch `dflash`). Card: 16 GB,
48 SMs, cc 8.6. Host: 124 GB RAM.

The sibling project already runs this architecture: nextsycl `llm/deepseek41` (docs/ports/deepseek41.md,
deepseek41-unsloth.md; silo `kernels/llm/deepseek41/silo/*.cpp`). It is a second semantic reference and a source of
measured lessons. SYCL code is not copied (CONTRIBUTING.md:10-13); ports carry an origin note.

Notation: `C`=5120 (n_embd), `T` = rows in the pass, `hc`=4, `H`=64 heads, `D`=512 head dim, `R`=64 rope dims,
`Dn`=448 non-rope dims, `qL`=1280, `iH`=32 indexer heads, `iD`=128 indexer dim, `E`=384 experts, `K`=6 used,
`F`=2304 expert ff. Tap names are llama.cpp `cb()` names. With `GGML_SCHED` / eval-callback dumps they appear as
`<name>-<il>`; global taps use il = -1 (`hc_init`, `hc_out`, `result_norm`, `result_output`). Every RMS norm in this
spec is `x * rsqrt(mean(x^2) + eps) [* w]` in f32.

## 0. Hyper-parameters (hdr-00001.txt)

| key | value | note |
|---|---|---|
| block_count | 40 | `compress_ratios` has 43 entries. The 3 extra belong to absent MTP layers; only [0,40) is read (L/src/models/deepseek4.cpp:47-53) |
| rms eps (`attention.layer_norm_rms_epsilon`) | 9.9999997e-21 (f32 of 1e-20) | used for **every** RMS norm: attn/ffn/q_a/kv/comp/indexer-k/output norms, the hc flat norm, the Engram norms |
| hyper_connection count / sinkhorn / eps | 4 / 20 / 1e-6 | |
| rope | freq_base 10000; yarn factor 16, orig ctx 65536, beta_fast 32, beta_slow 1; `compress_rope_freq_base` 160000; dims 64 | |
| q_lora / heads / kv heads / key=value length | 1280 / 64 / 1 / 512 | |
| sliding_window | 128 | |
| indexer heads x dim / top_k | 32 x 128 / 512 | |
| output groups / output lora | 8 / 1024 | |
| compress_ratios[0..40) | 0,0, 2 x18 (layers 2-19), 1 x20 (layers 20-39) | |
| kv_source_layers | 2, 8, 14, 20 | |
| indexer.source_layers | 2, 8, 14, 20, 24, 28, 32, 36 | |
| candidate source / top-k blocks / block size | 20 / 2048 / 8 | |
| ple.layers (Engram) / ngram / heads per ngram / dim | 1, 14 / 4 / 8 / 256 | 2 modules x 24 heads |
| experts / used / shared / ff | 384 / 6 / 1 / 2304 | |
| gating func / weights norm / scale | 4 (SQRT_SOFTPLUS) / true / 1.5 | |
| swiglu_clamp_exp / _shexp | 10 on every layer | |
| hash_layer_count | 0 | there is no V4 hash routing (`tid2eid`) in this model |
| tokenizer | gpt2 BPE, pre `joyai-llm`, 129,280 tokens, bos 0, eos 1, no auto BOS | `token_type` is present (unlike nextsycl's VQ file) |

Derived per layer (L/src/models/deepseek41.cpp:44-66). `kv_src[il]` is the last KV source at or before il, and
`topk_src[il]` is the last index source at or before il:

| layers | ratio | rope | KV rows read from (`kv_src`) | top-k from (`topk_src`) | owns |
|---|---|---|---|---|---|
| 0, 1 | 0 | base 10000, no YaRN | none (window only) | none | - |
| 2-7 | 2 | comp | 2 | 2 | layer 2: compressor (kv, gate, norm), indexer k + k_norm, indexer q_b + proj |
| 8-13 | 2 | comp | 8 | 8 | layer 8: same as layer 2 |
| 14-19 | 2 | comp | 14 | 14 | layer 14: same as layer 2, plus Engram |
| 20-23 | 1 | comp | 20 | 20 | layer 20: compressor (kv, norm; **no gate**), indexer k/k_norm/q_b/proj; candidate-block picker |
| 24-27, 28-31, 32-35, 36-39 | 1 | comp | 20 | 24 / 28 / 32 / 36 | layers 24, 28, 32, 36: indexer q_b + proj only (score layer 20's index keys inside layer 20's candidate blocks) |

"comp" rope means base 160000 with YaRN (section 1.4). Engram runs on layers 1 and 14 (the tensor list confirms this:
budget script `work/spec/budget.py`).

## 1. One layer, in order

Residual state: `X [T, hc=4, C]` f32 (the stream). Init (`hc_init`, L/src/models/deepseek41.cpp:1040): every stream is
a copy of the token embedding row (`token_embd` Q5_K, dequantized, no scale). One more piece of state is carried
between sublayers: `pre_prev [T, 4]`, which is null before layer 0.

### 1.1 Engram (layers 1 and 14 only; before anything else in the layer)

L/src/models/deepseek41.cpp:230-280 (hash) and :540-575 (module); applied at :1141-1145.

**Hash (host, per token, per module e = 0 for layer 1 and e = 1 for layer 14):**
- `cid(t) = engram.token_map[t]`. A table of 129,280 entries; `token_map[t]` is used, never `t` itself. A token
  outside the table, or an image/embedding row, is DEAD (-1).
- `toks[0]` = cid of the current token. `toks[s]` for s = 1..3 = cid of the token at pos-s. A shift is blocked when
  pos-s < 0 or the token is DEAD, and once a shift is blocked **every longer shift is blocked too**. A blocked slot
  takes `pad = token_map[engram.pad_token_id = 2]`.
- In uint64, wrapping:
  - `rolling = toks[0]*mult[e*4+0]`
  - for o in 1..3: `rolling ^= toks[o]*mult[e*4+o]`, then for h in 0..7: `col = (o-1)*8 + h`,
    `row = rolling % vocab[e*24+col] + offset[e*24+col]` (int32)
- `mult` = `ple.layer_multipliers` (8 values), `vocab` = `ple.head_vocab_sizes` (48 primes about 16M),
  `offset` = `ple.head_offsets` (absolute rows in the shared table).
- The previous 3 tokens come from the raw-window history (`get_prev_tokens`, L/src/llama-kv-cache-dsv4.h:238), so
  sessions must keep at least 3 tokens of history across chunks and rollbacks.

**Gather (`engram_rows`, :1011-1013):** 24 rows of `per_layer_token_embd` [256, 768,022,850] Q3_K, one 110-byte block a
row. Dequantize and concatenate them in col order to `rows [T, 6144]`. The table is read lazily from the file
(TENSOR_READ_LAZY, :163), all modules' ids are hashed first, then rows are prefetched (:369-377).

**Module (`build_engram`):**

| step | op | tap |
|---|---|---|
| kv = engram_kv · rows | `engram_kv` [6144 -> 25600] Q5_K; 25600 = (hc+1) x C | `engram_kv` |
| key_h = kv[h*C:(h+1)*C] for h < 4; value = kv[4C:5C] | | |
| dot_h = sum_d rms(X_h)[d] * rms(key_h)[d] * engram_gate[d,h] / sqrt(C) | no-weight RMS norms, eps 1e-20; `engram_gate` [5120, 4] F32 | `engram_dot` |
| g_h = sigmoid(sign(dot) * sqrt(max(abs(dot), 1e-6))) | sign(0) = +1 | `engram_gate` |
| X_h += value * g_h | for all 4 streams | `engram_out` |

Image rows get g = 0 (`engram_keep`, :385-393).

### 1.2 DSpark feature tap (layers 37, 38, 39 when a drafter is loaded)

`layer_inp-il = mean_h X_h`, taken **after** Engram and **before** this layer's mixes, i.e. the input of layer il (the
output of il-1) (L/src/models/deepseek41.cpp:1147-1158; mean in L/src/models/deepseek4.cpp:261-269).

### 1.3 Hyper-connection mixes and attention pre (lagged "single-pass mHC")

`mix(X, fn, scale, base)` (L/src/models/deepseek4.cpp:356-411):
- `flat = rms_norm(reshape(X, [T, 4C]))`, no weight, eps 1e-20.
- `m = hc_*_fn · flat` (`hc_*_fn` [20480, 24] F32), giving `m [T, 24]`. Tap `hc_mixes`.
- `pre[h] = sigmoid(m[h]*scale[0] + base[h]) + 1e-6` for h in 0..3. Tap `hc_pre`.
- `post[h] = 2*sigmoid(m[4+h]*scale[1] + base[4+h])`. Tap `hc_post`.
- `comb[s][d] = m[8 + 4s + d]*scale[2] + base[8 + 4s + d]`, where s = source stream and d = destination. Then Sinkhorn
  (fused op L/ggml/src/ggml-cpu/ops.cpp:11617-11700; unfused deepseek4.cpp:308-343). Tap `hc_comb`:
  1. For each s: softmax over d, then `+ 1e-6`.
  2. Normalize columns: for each d, divide by `(sum_s comb[s][d] + 1e-6)`.
  3. 19 times: normalize rows (for each s, divide by `sum_d + 1e-6`), then normalize columns.

  That is 20 column normalizations and 19 row normalizations in all.

`hc_pre(X, w) = sum_h w[h] * X_h` (:281-306). `hc_post(y, Xres, post, comb)[d] = post[d]*y + sum_s comb[s][d]*Xres_s`
(:413-448; nextcuda glm.h:23 uses the same `comb[d + 4s]` indexing).

**The lag (L/src/models/deepseek41.cpp:1043, 1161-1185).** This is the main difference from V4 (L/src/models/deepseek4.cpp:1226,
which collapses with the same layer's mix):

```
attn_mix = mix(X, hc_attn_fn, hc_attn_scale, hc_attn_base)        # from the attention INPUT stream
a_in     = pre_prev ? hc_pre(X, pre_prev) : X[:, 0, :]            # layer 0: copy 0; else the previous layer's FFN mix .pre
...attention(a_in)... -> y
X        = hc_post(y, X_before_attn, attn_mix.post, attn_mix.comb)        # tap hc_attn_post
ffn_mix  = mix(X, hc_ffn_fn, hc_ffn_scale, hc_ffn_base)            # from the FFN INPUT stream
f_in     = hc_pre(X, attn_mix.pre)                                 # tap hc_ffn_pre: the ATTENTION mix's pre, applied to the post-attention stream
pre_prev = ffn_mix.pre
...ffn(f_in)... -> z
X        = hc_post(z, X_before_ffn, ffn_mix.post, ffn_mix.comb)            # tap l_out
```

Tap `hc_attn_pre` = a_in. There is no `hc_head` (`n_embd_out_impl = n_embd`, :26). The output collapse uses the last
layer's `ffn_mix.pre` (:1235-1237).

### 1.4 Attention (`build_attention41`, L/src/models/deepseek41.cpp:577-947)

Input `a = rms_norm(a_in) * attn_norm` (tap `attn_norm`), shape [T, C].

**Rope parameters** (:596-611):
- ratio 0 (layers 0, 1): base 10000, freq_scale 1, ext_factor 0, attn_factor 1. Plain rope.
- ratio != 0 (layers 2-39): base 160000, freq_scale 1/16, ext_factor 1, beta_fast 32, beta_slow 1, n_ctx_orig 65536,
  and attn_factor = 1/(1 + 0.1 ln 16) = 0.78293. This cancels ggml's YaRN mscale (1.27726), so the net magnitude
  scale is 1 (L/src/models/models.h:1331-1338).
- Mode `LLAMA_ROPE_TYPE_NORM`: **adjacent pairs** (x[2i], x[2i+1]) (L/src/llama-model.cpp:3886-3920).
- Rotated range: `ggml_rope_set_offset(t, D-R)` rotates **the last 64 dims** [448, 512) of each 512 head
  (L/ggml/include/ggml.h:1867-1873). In the indexer, the last 64 of 128.
- Pair i (0..31) of the rotated range: `theta_ext = pos * base^(-2i/64)`, `theta_int = theta_ext/16`, and
  `theta = theta_int*(1-ramp_i) + theta_ext*ramp_i` with `ramp_i = 1 - clamp((i - lo)/max(0.001, hi - lo), 0, 1)`.
- YaRN corr dims for base 160000: lo = floor(15.45) = 15, hi = ceil(24.71) = 25. Pairs below 15 keep the original
  frequency, pairs above 25 are divided by 16, and the ones between are blended. The indexer uses the same table
  (computed with ggml's `rope_yarn_corr_dims`).

**Projections:**

| step | op | shape / type | tap |
|---|---|---|---|
| qr = rms_norm(wq_a · a) * attn_q_a_norm | `attn_q_a` Q8_0 | [T, 1280] | `qr_norm` |
| q = rope(wq_b · qr) | `attn_q_b` Q5_K. **No per-head q norm** (V4 has one at deepseek4.cpp:899) | [T, 64, 512] | `q` |
| kv = rope(rms_norm(wkv · a) * attn_kv_a_norm) | `attn_kv` Q8_0 | [T, 1, 512] | `kv` |

**Raw window cache.** Every layer stores `kv` (post-rope, 512) in a sliding-window K-only cache. Query at p sees raw
positions p' with p - p' < 128, i.e. 128 keys including itself (L/src/llama-hparams.h:576-579). K = V: the same
512-wide row is the key and the value.

**Compressor** (kv source layers 2, 8, 14, 20 only; :630-680):
- Per token: `skv = attn_compressor_kv · a` [512] BF16. `ssc = attn_compressor_gate · a` [512] BF16 (ratio 2), or 0
  (ratio 1: there is no gate tensor, and a softmax over one element is 1).
- Rows are kept in an f32 ring state of `ratio` rows (L/src/llama-kv-cache-dsv4.cpp:1400-1414: state_size = ratio in
  V4.1, no overlap, no APE).
- When `(pos+1) % ratio == 0`, block b = pos/ratio closes over tokens [b*ratio, b*ratio + ratio):
  - `comp = sum_j skv_j * softmax_j(ssc_j)`. The softmax is **per channel** over the ratio tokens (:654-657).
  - `comp = rms_norm(comp) * attn_compressor_norm`. Tap `comp_latent` (RoPE-free).
  - `ik = rope(rms_norm(indexer.attn_k · comp) * indexer.k_norm)` [128], rope offset 64 (:663-664).
  - `comp = rope(comp)`, rope offset 448.
  - The rope position of both is **the block's first token b*ratio** (`state_write_pos`,
    L/src/llama-kv-cache-dsv4.cpp:541-547).
  - Row b of the compressed cache = `concat(comp[512], ik[128])` = 640 values (:667-668).
- Visibility: query at p sees compressed rows `[0, (p+1)/ratio)` (L/src/llama-kv-cache-dsv4.cpp:521-522,
  L/src/llama-graph.cpp:1029-1032). At ratio 1 a token's own compressed row is visible to it. At ratio 2 it is visible
  once its block closes.
- Layers with kv_src != il read the source's rows; they own no storage. llama.cpp builds per-device mirrors only when
  the source sits on another GPU (L/src/llama-kv-cache-dsv4.cpp:1307-1329).

**Indexer** (index source layers; :699-812). It is used only when at least one compressed row is visible (`ci.kq_mask`);
before that the layer is window-only (:689-691).
- `iq = rope(indexer.attn_q_b · qr)` [T, 32, 128] BF16. Its input is **qr** (the normed q_a), not `a`. Rope offset 64,
  comp params.
- `iw = (indexer.proj · a) / sqrt(128*32)` [T, 32] BF16.
- `ik_j` = the last 128 dims of compressed row j of `kv_src[il]`'s storage.
- `score[t, j] = sum_h relu(iq[t,h] · ik_j) * iw[t,h] + mask[t, j]`, where mask is 0 when visible and -inf otherwise.
  There is no other scale (fused op L/ggml/src/ggml-cpu/ops.cpp:12930-13000; unfused :746-751). Tap `idx_score`.
- **Layer 20 (candidate source, `pick_blk`):**
  - Pad score to a multiple of 8 with -inf.
  - `bmax = max over each block of 8` [n_blk = ceil(n_comp/8)].
  - Add `cand_pin`: +1e30 on the block holding the newest visible row (nv-1)/8 (:395-409; a finite pin keeps all -inf
    blocks at -inf). Tap `cand_block_score`.
  - `cand_sel = top_k(bmax, min(2048, n_blk))`.
  - Layer 20's own top-k uses its **unrestricted** score.
- **Layers 24, 28, 32, 36 (`use_blk`):** add a block mask, 0 on the 2048 blocks layer 20 picked for **the same query**
  and -inf elsewhere (tap `cand_mask`, :765-788), then take top-k. A port can score only the 16,384 candidate rows.
- `top_k = top_k(score, min(n_comp, 512))`. Tap `idx_top_k`. The order is unspecified. When fewer than 512 rows are
  visible, masked rows are picked and stay masked by the gather mask.
- Layers that are not an index source use `topk_of[topk_src]` (computed earlier in the same pass).

**Attention core** (:815-930; window only for ratio 0: `build_raw_attention`, L/src/models/deepseek4.cpp:807-841):
- Keys = `[raw window rows | compressed rows top_k (the first 512 dims only)]`. V = the same rows.
- `scores = q·k / sqrt(512)` for all 64 heads against the one KV head.
- **Attention sink** per head: `attn_sinks` [64] F32 is an extra logit in the softmax denominator only (no value).
- Mask: the raw window mask, concatenated with the compressed visibility at the selected rows (`comp_kq_mask_sel` /
  `comp_kq_mask`).
- Out [T, 64, 512]. Taps: `attn_raw` (ratio 0) / `attn_comp`.
- In the gather path, ids are sorted ascending before FA (`comp_top_k_sorted`, :837-845), so the sum order is
  deterministic. The dense path (`LLAMA_DSV41_SPARSE=0`) gives the same math in another key order.
- Hadamard `k_rot` appears only with a quantized K cache. An f16/bf16/f32 cache has none (:815-820).

**Output:**
- `o = rope_back(out)` on the last 64 dims, at **the query position**, with the same layer params (inverse rotation).
  Tap `attn_derope` (:932-936).
- Group g = heads 8g..8g+7, so `o_g` is [T, 4096]. `oa_g = attn_output_a[g] · o_g` [1024]. `attn_output_a` is stored
  [4096, 8192] Q5_K and viewed [4096, 1024, 8] (TENSOR_ALLOW_RESHAPE, :176). Tap `attn_wo_a`.
- `y = attn_output_b · concat_g(oa_g)` [8192 -> 5120] Q5_K, group-major. Tap `attn_out`.

### 1.5 FFN (L/src/models/deepseek41.cpp:1187-1221; L/src/llama-graph.cpp:2440-2830)

| step | op | tap |
|---|---|---|
| f = rms_norm(f_in) * ffn_norm | | `ffn_norm` |
| logits = ffn_gate_inp · f | [5120 -> 384] **F32 weights, F32 accumulate** (:205-207) | `ffn_moe_logits` |
| p = sqrt(softplus(logits)) | softplus(x) = x when x > 20, else log1p(exp(x)) (L/ggml/src/ggml-cpu/unary-ops.cpp:80-82) | `ffn_moe_probs` |
| sel = argsort_top_k(p + exp_probs_b, 6) | text rows use `exp_probs_b`; a ubatch that carries embeddings (images) uses `exp_probs_b_vl` (:1194-1197) | `ffn_moe_probs_biased`, `ffn_moe_topk` |
| w = p[sel] (unbiased) / (sum + 1e-20) * 1.5 | the +1e-20 is V4.1-specific (llama-graph.cpp:2564-2567) | `ffn_moe_weights`, `_weights_norm`, `_weights_scaled` |
| per expert e: h = swiglu_clamp(gate_e · f, up_e · f) | `silu(min(g,10)) * clamp(u,-10,10)` (L/ggml/src/ggml-cpu/ops.cpp:3755-3759) | `ffn_moe_gate`, `ffn_moe_up`, `ffn_moe_swiglu_limited` |
| d_e = down_e · h | [2304 -> 5120] | `ffn_moe_down` |
| moe = sum_e w_e * d_e | no per-expert output norm (that is Ergo's, llama-graph.cpp:2781-2796) | `ffn_moe_weighted`, `ffn_moe_out` |
| sh = down_sh · swiglu_clamp(gate_sh · f, up_sh · f) | Q5_K, clamp 10 (llama-graph.cpp:2245-2253) | `ffn_shexp` |
| z = moe + sh | | `ffn_out` |

Then `X = hc_post(z, ...)`, tap `l_out`.

### 1.6 Head

- `h = hc_pre(X, pre_prev)`, the last layer's FFN pre-mix. Tap `hc_out`.
- `rms_norm(h) * output_norm`. Tap `result_norm`; this is also `t_embd`.
- `output` [5120 -> 129280] Q5_K. Tap `result_output` (:1228-1246).

### 1.7 Token row vs prompt pass

- **Decode row (T = 1):**
  - The compressor emits a row every token on layer 20, and every 2nd token on layers 2, 8 and 14.
  - Indexer cost on layer 20 is n_ctx x 32 x 128 MACs (128K: 0.54 G MACs, 33.5 MB of index keys at f16).
  - Layers 24-36 score only 16,384 candidate rows.
  - Attention reads 128 + 512 keys.
- **Prompt pass:** the same ops, batched over T. Per query t:
  - its own causal window, built from in-batch keys plus the ring;
  - its own n_visible;
  - its own top-k;
  - its own candidate blocks.

  Compressor blocks may close inside the batch. Rows are written before attention reads them in the same layer
  (:668, then :695).
- **Prompt pruning** (L/src/models/deepseek41.cpp:969-1138):
  - Layers 21-39 write no persistent cache except the 128-token raw window. So for the rows of a pass that end more
    than `n_swa + n_rs_seq` before the last output position, llama.cpp stops after layer 20 (`prune_layer_id` = the
    last kv source = 20).
  - It requires no Engram layer after 20 and cand_src <= 20.
  - It roughly halves prompt work for long prompts. **Dumps of layers 21-39 from a prompt pass then hold only the last
    `n_slice_rows` rows.**
  - DSpark `layer_inp` rows outside the window are zero-padded (:1149-1155).
- **Image rows (skippable for text):**
  - `exp_probs_b_vl` router bias;
  - Engram gate 0;
  - bidirectional attention inside an image span (`LLAMA_NON_CAUSAL_TYPE_SWA_FULL`, deepseek4.cpp:61-63);
  - the mmproj vision tower.

## 2. Cache state and its size

| state | layers | per entry | count | dtype in llama.cpp |
|---|---|---|---|---|
| raw window (K = V) | all 40 | 512 | `PAD(min(ctx, 128 + n_ubatch), 256)` cells (L/src/llama-kv-cache-iswa.cpp:73); a port needs 128 + max verify rows | `-ctk`, default f16 |
| CSA compressed rows (ratio 2) | owners 2, 8, 14 | 640 = 512 latent + 128 index key | ctx/2 (padded to 256) | `-ctk` |
| HCA compressed rows (ratio 1) | owner 20 | 640 | ctx | `-ctk` |
| compressor ring state (kv + score) | 2, 8, 14 (2 rows); 20 (1 row) | 512 + 512 | ratio | F32 (L/src/llama-kv-cache-dsv4.cpp:990-991) |
| Engram history | - | 3 token ids | - | host |
| DSpark features / draft ring | 3 drafter stages | 512 | 129 + block | f16 default |

Per token of context (f16): CSA 3 x 0.5 x 640 x 2 = 1,920 B, HCA 1 x 640 x 2 = 1,280 B, so **3,200 B/token**. Raw
window and states are fixed: 40 x 768 x 512 x 2 = 31.5 MB at n_ubatch 512.

| context | compressed (f16) | compressed (f32) | + window |
|---|---|---|---|
| 32K | 104.9 MB | 209.7 MB | + 31.5 MB |
| 128K | 419.4 MB | 838.9 MB | + 31.5 MB |

On one 16 GB card the cache is negligible: 128K at f32 is 0.87 GB. Cross-layer sharing means 4 owner layers instead
of 38. Work buffers dominate: the indexer score row (n_ctx f32 per query) and the prompt pass's `[T, n_comp]` scores,
which llama.cpp chunks to about 2^26 elements (:718-722).

## 3. Memory budget (from the header dumps)

Computed by `work/spec/budget.py` (ggml block sizes). GB = 1e9 B.

| class | tensors | type | GB | where |
|---|---|---|---|---|
| attention: q_a / q_b / kv / wo_a / wo_b | 40 each | Q8_0 / Q5_K / Q8_0 / Q5_K / Q5_K | 0.279 / 1.153 / 0.111 / 0.923 / 1.153 = **3.619** | GPU |
| compressor kv + gate + norm | 4 + 3 + 4 | BF16 / F32 | 0.037 | GPU |
| indexer q_b, proj, attn_k, k_norm | 8, 8, 4, 4 | BF16 / F32 | 0.088 | GPU |
| hc_attn_fn + hc_ffn_fn (+ base, scale) | 80 | F32 | 0.158 | GPU |
| router `ffn_gate_inp` + 2 biases | 40 + 80 | F32 | 0.315 | GPU |
| shared expert gate / up / down | 120 | Q5_K | 0.972 | GPU |
| engram_kv + engram_gate | 2 + 2 | Q5_K / F32 | 0.216 | GPU |
| norms, sinks | | F32 | 0.003 | GPU |
| output | 1 | Q5_K | 0.455 | GPU |
| **dense on GPU** | | | **5.86** | |
| token_embd | 1 | Q5_K | 0.455 | host (one row a token) |
| per_layer_token_embd (Engram table) | 1 | Q3_K [256 x 768,022,850] | **84.48** | file / SSD (48 rows x 110 B = 5,280 B a token) |
| routed experts gate / up / down | 40 each | IQ1_M / IQ2_XXS / IQ2_XS | 44.874 / 44.874 / 42.326 = **132.07** (123.0 GiB) | RAM + SSD |
| **file total** | 1,043 | | 222.87 | |

Per expert (one matrix of 11,796,480 weights): IQ1_M 2.580 MB, IQ2_XXS 3.041 MB, IQ2_XS 3.410 MB.

Expert types by layer (gate / up / down; gate and up always share a type):

| layers | gate, up | down | bytes / expert (g+u+d) |
|---|---|---|---|
| 0-6, 9, 13, 14, 16, 20, 21, 30 | IQ1_M | IQ1_M | 7,741,440 |
| 7, 8 | IQ1_M | IQ2_XXS | 8,202,240 |
| 11, 12, 15, 24, 29, 31, 32, 36, 37 | IQ2_XXS | IQ1_M | 8,663,040 |
| 10, 18, 22, 25, 28 | IQ2_XXS | IQ2_XXS | 9,123,840 |
| 17, 19, 27, 34, 35 | IQ2_XS | IQ1_M | 9,400,320 |
| 23, 26, 33 | IQ2_XXS | IQ2_XS | 9,492,480 |
| 38 | IQ2_XS | IQ2_XXS | 9,861,120 |
| 39 | IQ2_XS | IQ2_XS | 10,229,760 |

**Routed expert bytes a decoded token: 6 x sum over 40 layers = 2,063.6 MB** (mean 8.60 MB an expert). That is
2.06 GB/token when nothing is cached.

Fit:
- The model is 222.9 GB against 124 GB of RAM. The Engram table (84.5 GB) stays on the SSD and is read a row at a time
  (nextsycl measured 0.11 ms a token; deepseek41.md:49).
- Experts (132 GB) need RAM plus SSD tiers, like Ergo. About 100 GB of RAM can hold roughly 75% of experts; pinned RAM
  must be capped (ergo.md:116-118).
- GPU: 5.86 GB dense + under 1 GB cache and work leaves roughly 8 GB for a VRAM expert cache, about 930 experts (6%).
- A prompt touches about 80% of experts even at 100 tokens (nextsycl deepseek41-unsloth.md:54-58), so prompt speed is
  the non-resident bytes over SSD bandwidth.
- Dense bytes read a token: about 5.86 GB from VRAM.

## 4. DSpark drafter (`DeepSeek-V4.1-Flash-1214-DSpark.gguf`, 8.50 GB)

Header: `work/hdr-dspark.txt`. Arch `dflash`, DSpark selected by the presence of `markov_w1` (L/src/models/dflash.cpp:38-43,
84-87); graph in L/src/models/dspark.cpp. Run with `--spec-type draft-dspark` (common/speculative.cpp:78; also inferred
from metadata, common/arg.cpp:586-593). The target refuses an MTP graph (L/src/models/deepseek41.cpp:222-226).

**Contents (78 tensors):**

| part | tensors | type | bytes |
|---|---|---|---|
| 3 stages x routed experts (128 experts, 3 used, ff 2304) | `blk.{0..2}.ffn_{gate,up,down}_exps` | MXFP4 | 7.22 GB (18.8 MB an expert) |
| 3 stages x attention (q_a, q_b, kv, wo_a, wo_b) + shared expert | | BF16 | 1.26 GB with the globals below |
| `fc` [15360 -> 5120], `markov_w1`, `markov_w2` [256 x 129280] | | BF16 | (included above) |
| norms, sinks, router [5120 x 128], exp_probs_b, hc fn/base/scale, `enc.output_norm`, `output_norm`, `conf_proj` [5376 -> 1] | | F32 | 19.9 MB |

Metadata: `block_count` 3, `block_size` 5, `target_layers` [37, 38, 39], `sample_from_anchor` true,
`has_confidence_head` true, `single_pass` true, `compress_ratios` [0,0,0], `mask_token_id` 128799, sliding window 128.
There is no token_embd and no output: both come from the target (Q5_K) (dflash.cpp:292-313).

**Run (L/src/models/dspark.cpp, common/speculative.cpp):**

1. **Features.** For each verified target position p, take `concat(layer_inp-37, -38, -39)` (the hc-mean of those
   layers' **inputs**, section 1.2) [15360] f32. Then `main_x = rms_norm(fc · feat) * enc.output_norm` (dflash.cpp:272-289).
   **Injection**: each stage writes `rope(rms_norm(wkv · main_x) * attn_kv_a_norm)` into its own window ring at
   position p. There is no attn/hc/MoE on context rows (dspark.cpp:665-686). Only the last 128 + n_rs rows of a long
   prefill are injected (speculative.cpp:1240-1258).
2. **Block.** `[last accepted token at pos0, mask(128799) x (n-1)]`, embedded with the target's `token_embd`.
   - 4 hc streams of the embedding.
   - 3 stages, each a full V4.1 layer: lagged mHC, MQA 64 x 512 with sinks, plain rope base 10000 on the last 64,
     de-rope, grouped output, sqrt-softplus MoE 128/3 with clamp 10, shared expert.
   - **Non-causal** across the block, window 129 (`n_swa + 1`, dspark.cpp:39-42), every query using the anchor's mask
     row (speculative.cpp:1154; dspark.cpp:718-719).
   - Then `hc_out` (last FFN pre-mix), `output_norm`, and the target's `output`.
3. **Markov head.** `logits_i += markov_w2 · markov_w1[prev_i]` (rank 256), with `prev_0` = anchor and
   `prev_{i+1} = argmax(logits_i + bias_i)` (dspark.cpp:269-274, 349-425). Drafts are greedy.
4. **Confidence.** `sigmoid(conf_proj · [hc_out (un-normed); markov_w1[prev]])`. With `--spec-draft-p-min > 0` the
   block is cut at the first slot below p_min (speculative.cpp:1626-1633).
5. **Verify.** One target pass over [anchor, drafts]; accept the exact-match prefix (the server does exact match even
   at temp > 0: no q from this head, server-context.cpp:4944-4957). Remove the draft block's K from the draft ring
   (server-context.cpp:3956) and re-inject features for every verified row.
6. Default n_max is 3 (common/common.h:351); the clamp is 5.

**Traps:**
- Features are layer **inputs** as the hc **mean**: not `l_out` of 37-39, not the hc_pre collapse, not post final
  norm. Ergo hit exactly this input-vs-output trap (ergo.md:53-56; dspark.rs:188 uses `t - 1`).
- llama.cpp's draft ring is **f16** by default (common/common.h:370). K is RMS-normed then roped, so |k| <= 22.6 x
  max|attn_kv_a_norm|. That is safe unless that weight exceeds about 2.9e3; it is not yet checked because the tail of
  the file is still downloading (`work/scratch/normstats.py`). q has no head norm, so overflow risk is in q·k. Keep
  q·k and softmax in f32. Ergo's drafter overflowed f16 V at 1.9e5 (reference/ergo/README.md:12-13), which needed V/64.
- eps is 1e-20 again: it underflows in f16, so all norms run in f32.
- Target pruning zero-fills `layer_inp` outside n_swa + n_rs. The injection window must equal that window.
- The drafter's experts are **MXFP4**; nextcuda has no MXFP4 product yet. Residency on 16 GB: target dense 5.86 GB +
  drafter BF16 1.26 GB + drafter experts 7.22 GB = 14.3 GB, which leaves nearly nothing for target experts. A block of
  5 rows touches up to 45 drafter experts (0.85 GB) if they are streamed. Decide by measurement: drafter experts in
  VRAM vs host GEMV (an engine option, not a variant memory size).
- Rollback after a partial accept must restore the ratio-2 compressor ring state and the Engram history. llama.cpp
  uses `n_rs_seq` snapshot planes (L/src/llama-kv-cache-dsv4.h:176-178; :315-319). Compressed rows written for
  rejected positions are overwritten by position, so their slots need no cleanup, only the visibility counter.

## 5. Mapping to nextcuda (engine kernel / silo / card variant)

Layout:
- Engine crate `llm/deepseek41` (`nextcuda-llm-deepseek41`), depending on crates/ and llm/contract only.
- Plain kernels in `kernels/llm/deepseek41/ds41.{h,cu}` with C names `ns_llm_deepseek41_*`, bound in `src/ffi.rs`.
- Silo in `kernels/llm/deepseek41/silo/*.cu` + `silo.h` (C names `ns_ds41s_*`, each op with `_supported(shape)`), built as
  `dist/silo/libnextcuda-deepseek41.so`. `NS_SILO=0` runs the engine kernels only.
- Card variant `kernels/llm/deepseek41/silo/variants/a16g48/`: `variant.yml` matching `vram_mb_min 15000, vram_mb_max 17500,
  units_min 48, units_max 48, cc_min 86, cc_max 86`, and only the ops that differ.
- Model of a silo: `kernels/llm/inkling2/silo/` (silo.h API, `draft.cu` DSpark ops, `pattn.cu`/`pgemm.cu` prompt
  kernels).
- "Copy" below means copy into ds41.cu with an origin note: engines never link each other (CONTRIBUTING.md:17-23).

| piece | (a) engine kernel (plain, correct) | (b) silo (tuned copy) | (c) card variant 16G/48SM/cc86 |
|---|---|---|---|
| RMS norm (+ weight), eps 1e-20 | shared `ns_nh_rms_norm` (kernels/llm/nemotronh/nh.h:40) | fused `ns_ds41s_rms_xq` (norm straight to Q8_1/Q8_0 activations, as inkling2 silo.h `ns_ink2s_rms_xq`) | - |
| dense products Q8_0 / Q5_K / Q3_K / IQ* | shared `ns_nh_mmvq`, `ns_nh_mmvq_ptrs`, `ns_nh_dequant_f16_2d` (nh.h:60-89; all ggml types of this file supported) | repacked decode GEMV (inkling2 `mv.cu` pattern), prompt GEMM on mma.sync (`pgemm.cu` pattern) | tile sizes for 48 SMs if they differ |
| BF16 products (compressor, indexer, drafter dense) | **new** `ns_llm_deepseek41_gemv_bf16` / `gemm_bf16` (nh has BF16 dequant only; glm `gemv_half` is f16) | bf16 mma | - |
| hc mixes (flat RMS + [20480 -> 24] F32 + sigmoid/Sinkhorn) | adapt copy of glm5next `hc_pre` (glm.h:21, glm.cu `hc_dots_k`:48, `hc_mix_k`:75) **split into mix and apply**, because the pre is applied one sublayer later (1.3) | fused `hc_post + next mix + pre + norm` (nextsycl `ns_ds41_hc_post_pre_in`) | - |
| hc_post, hc_mean (DSpark tap) | copy glm5next `hc_post`/`hc_mean` (glm.h:23-26; same comb indexing) | fused with the next mix | - |
| q_a / q_b / kv / norms | dense products + norm; MLA code in glm5next lib.rs:530-592 minus k_b/v_b absorption | fuse q_a + kv + indexer proj as one product on `a` (same input) | - |
| rope: NORM pairs, last 64 of 512 (and 64 of 128), YaRN | **new** `ns_llm_deepseek41_rope_tail` from an f64 cos/sin table per layer class (2 tables: base 10000 plain; 160000 YaRN), + `rope_back`. Ergo's table rope (ergo.h:18) is the model; no YaRN exists in nextcuda | fused into q/kv epilogues and the attention epilogue (de-rope) | - |
| raw window ring (128 + verify rows) | adapt ergo `kv_store` ring (ergo.h:22) for K-only 512 | int8/fp8 window (nextsycl stores E4M3) | - |
| compressor (ratio 2 per-channel softmax, ratio 1 passthrough) + comp norm + index-key + rope -> 640-row cache | **new** `ns_llm_deepseek41_compress` (glm5next `idx_pool` glm.h:70 has the softmax-gated pooling shape but other ratio/overlap/APE) | fused | - |
| indexer scores relu(q·k)·w, mask | adapt copy of glm5next `idx_score` (glm.h:73; 32 x 128 fits) | split-K over n_ctx (layer 20 at 128K), f16/int8 keys | split factor by SM count: enumerated option `idx_split` set in `settings:` |
| candidate blocks (block max, pin, top-2048) + restricted scoring | **new** `ns_llm_deepseek41_cand_pick`, `cand_score` (scores only inside candidates) | fused into idx_score | - |
| top-k 512 (and 2048) | copy glm5next radix `topk` (glm.h:76; ascending, ties by index) | - | - |
| attention: 64 q-heads x 1 KV head, D=512, K=V, sinks, window 128 + gathered 512 rows | **new** `ns_llm_deepseek41_attend` (decode) / `attend_many` (prompt) built from glm5next `attend_k` (512-lane latent, glm.cu:350) + inkling2 sink/window and position-split logic (ink.h:75-84) | flash-decoding split over keys (playbook :87-96), `pattn.cu`-style mma prompt kernel | split count by SMs: enumerated option |
| grouped wo_a (8 x [4096 -> 1024]) + wo_b | batched dense product (8 matrices) | one launch for all 8 groups | - |
| router sqrt(softplus) + bias select + 1e-20 norm + 1.5 | adapt glm5next `moe::route` (moe.rs:57-75: sigmoid -> sqrt-softplus, floor 6.1e-5 -> +1e-20) | GPU router `ns_ds41s_router` (inkling2 `ns_ink2s_router` pattern) | - |
| experts IQ1_M / IQ2_XXS / IQ2_XS SwiGLU-clamp-10 | GPU: shared `ns_nh_mmvq_ptrs` + copy glm5next `swiglu` (glm.h:52, clamp form identical). CPU: ergo cpu IQ1_M/IQ2_XXS; **IQ2_XS CPU product is new** | grouped expert GEMM for prompts (`ns_llm_ergo_experts_many` pattern, ergo.h:35-47), fused gate+up+clamp | - |
| expert store RAM + SSD + VRAM cache | adapt ergo store (store.rs, heat.rs, io.rs O_DIRECT, cpu/split.rs cost model); glm5next's all-in-RAM store does not fit (132 GB) | - | **yes**: expert placement / VRAM cache policy as enumerated engine options (`spread|pack`, cold-skip off/on) chosen in `settings:`; never a size (sizes come from `Gpu::free_or_guess`) |
| shared expert | dense products + swiglu clamp (glm5next `gated()` lib.rs:795, on an aux stream) | fused | - |
| Engram hash + row reads | **new** host hash (Rust) + O_DIRECT row reader (nextsycl engram.rs; qwen4 ple.rs:1-40 for the reader); dequant via shared `ns_nh_dequant_f32` (Q3_K) | - | - |
| Engram module (kv product, gates, add) | engram_kv by dense product; **new** `ns_llm_deepseek41_engram_gate` (qwen4 `ns_qw4_ple_gate` qw4.h:93 has the sign·sqrt gate) | fused | - |
| embedding Q5_K row | shared `ns_nh_embed` (nh.h:89) | - | - |
| head Q5_K + argmax/sample | dense product; argmax/sample copied from inkling2 (ink.h:104-106) | `ns_ds41s_` GPU argmax with probability | - |
| DSpark drafter | adapt ergo `dspark.rs` (block pass, markov, confidence, verify/rollback) and inkling2 `engine/dspark.rs` | `draft.cu` (feature put/norm, markov bias argmax, fold), as inkling2 silo `draft.cu`; **new MXFP4 expert product** | drafter-experts-in-VRAM vs host: enumerated option set in `settings:` |
| GGUF, shards, tokenizer, chat | crates/gguf (IQ1_M/IQ2_XS/Q3_K/BF16 present); crates/tok `joyai-llm` pre and `deepseek4_chat` (crates/tok/src/lib.rs:285, :826); check the thinking-mode template | - | - |

Card-specific: cc 8.6 has no FP8 tensor cores (FP8/E4M3 caches need conversion in software). That is decided inside
the silo from `cudaGetDeviceProperties`, not by a variant. The variant carries only split factors, tile shapes and
placement options measured on this card.

## 6. Traps found in the code

1. **Lagged mHC pre-mix** (L/src/models/deepseek41.cpp:1043, 1165, 1180):
   - Attention input of layer L = the pre of L-1's FFN mix; layer 0 uses stream copy 0.
   - FFN input = the attention mix's pre applied to the post-attention stream.
   - Final collapse = the last FFN mix's pre. There is no hc_head (unlike V4 and nextsycl's V4 head).
2. **No per-head q RMS norm** in V4.1 (deepseek41.cpp:613-617) where V4 has one (deepseek4.cpp:899).
3. **K = V, rope on the last 64 dims (offset 448), adjacent pairs**:
   - the attention output is de-roped at the query position (deepseek41.cpp:932-936);
   - YaRN on layers 2-39 with base 160000, plain base 10000 on layers 0-1;
   - YaRN mscale is cancelled (models.h:1331-1338).
4. **Compressed-row rope position = the block's first token**, while visibility is `(p+1)/ratio`. At ratio 1 a token
   sees its own compressed row as well as its own window row.
5. **Cross-layer sharing:**
   - only layers 2, 8, 14, 20 run a compressor;
   - layer 20 has no gate tensor (ratio 1: weight 1);
   - index keys live inside the 640-wide compressed row;
   - top-k is computed on 8 layers and reused by the rest;
   - layer 20's 2,048 candidate blocks of 8 restrict layers 24-36, per query, with a +1e30 pin on the newest block
     (deepseek41.cpp:331, 755-788).
6. **eps = 1e-20 in the file** for every norm (hdr-00001). A kernel that floors eps (e.g. 1e-6) changes the output. Use
   f32. The router normalization is `sum + 1e-20` too, not the 6.1e-5 clamp other DeepSeeks use (llama-graph.cpp:2564-2567).
7. **Router:**
   - F32 weights and F32 accumulation;
   - p = sqrt(softplus(x)) with softplus = x above 20;
   - the bias selects only;
   - weights are the unbiased p, normalized, then x1.5;
   - **no per-expert output norm** (Ergo's trap does not apply).
   - nextsycl measured 6th/7th gaps near 0.014 (deepseek-v4-flash-0731.md:72-85), so expect route flips against a BF16
     or f16 router.
8. **swiglu clamp form**: silu(min(g,10)) * clamp(u,-10,10). Clamp the gate **before** silu, for experts and the shared
   expert alike (ops.cpp:3755-3759).
9. **Engram:**
   - ids go through `engram.token_map` before hashing;
   - blocking cascades, with the pad from `token_map[2]`;
   - uint64 wrapping multiply then XOR;
   - offsets are absolute rows in one 768M-row table;
   - the hash needs the previous 3 tokens across ubatch and rollback boundaries;
   - the gate is sigmoid(sign·sqrt(max(abs(dot), 1e-6))), added to all 4 streams before the layer's mixes.
10. **Prompt pruning changes dump shapes:** for layers 21-39 llama.cpp computes only the last `n_swa + n_rs_seq` rows of
    a prompt pass (deepseek41.cpp:969-1138). Compare those rows only, or dump with `--embeddings` (which disables
    pruning, :976). It also explains why llama.cpp logits differ by batch size (:470-471).
11. **llama.cpp caches are f16 by default** (raw window and compressed rows). Hadamard rotation appears only for
    quantized caches. For clean reference taps run llama.cpp on the CPU with `-ctk f32` (or match f16 rounding of
    `kv` and the comp rows).
12. **Top-k order is unspecified**. The gather path sorts ids ascending before attention (:837-845). Two attention
    paths (`LLAMA_DSV41_SPARSE`) give different summation order, so tolerance-compare `attn_comp`.
13. **`compress_ratios` has 43 entries** for 40 layers; `llama_model_n_swa()` returns 0 for this arch on purpose
    (llama-model.cpp:3807-3810). Window rollback alone is not enough because the compressor state also needs it.
14. **DSpark** (section 4): layer-input tap (not output), f16 draft ring, MXFP4 experts, window 129, mask token 128799,
    target embed/head shared, exact-match acceptance, injection window equal to the pruning window.

## 7. Checks and gate

- **Kernel selftests** (`nextcuda llm selftest`-style, the engine's `kernels` command against host f64/f32):
  - dequant/products bit-exact against ggml `dequantize_row_*` for IQ1_M, IQ2_XXS, IQ2_XS, Q3_K, Q5_K, Q8_0, BF16
    (and MXFP4 for the drafter), using the C harness pattern of reference/glm5next;
  - rope_tail/rope_back for both tables (round trip = identity);
  - Sinkhorn against the fused CPU op;
  - compressor ratio 1/2;
  - idx_score with mask, cand_pick, radix top-k (ties);
  - attention with sinks + window + gather against a naive softmax;
  - router (sqrt-softplus, bias, 1e-20);
  - swiglu clamp;
  - Engram hash against a Python port of `engram_hash` on fixed ids, including sequence start and DEAD tokens.
- **llama.cpp reference** (`reference/deepseek41/`: build.sh pinned to a10292098 on the CPU, `dsv41-ref.cpp` writing
  tokens, gen.tsv, logits and `<tap>.f32`, compare.py with cosine / rel-err / top-1 / KL, as reference/glm5next).
  Taps per layer, compared over the last rows only for layers above 20 in prompt passes:
  - `engram_rows`, `engram_kv`, `engram_dot`, `engram_gate`, `engram_out` (layers 1, 14);
  - `hc_mixes`, `hc_pre`, `hc_post`, `hc_comb`, `hc_attn_pre`, `attn_norm`, `qr_norm`, `q`, `kv`;
  - `comp_latent` (2, 8, 14, 20), `idx_score`, `cand_block_score` (20), `cand_mask` (24-36), `idx_top_k` (compare as
    sets), `attn_raw` / `attn_comp`, `attn_derope`, `attn_wo_a`, `attn_out`;
  - `hc_attn_post`, `hc_ffn_pre`, `ffn_norm`, `ffn_moe_logits`, `ffn_moe_probs`, `ffn_moe_topk`,
    `ffn_moe_weights_scaled`, `ffn_moe_out`, `ffn_shexp`, `ffn_out`, `l_out`;
  - `layer_inp` (37-39);
  - globals `hc_init`, `hc_out`, `result_norm`, `result_output`.

  Drafter taps: `inp_target_features`, `main_x`, `kv_injected`, the block's `hc_attn_pre`..`l_out`, `hc_out`,
  `result_output`. Prompts: short (under 128 tokens: window only on most layers), past 512 compressed rows (2K), and
  past 16K rows (candidate restriction engages; layer 20 at ratio 1).
- **Contract checks:** `spec-check` (verify rows bit-identical to one-token decode, including compressor ring rollback),
  `batch-check`, `check` against the dump, `bench`, `bench --needle` (128K).
- **Silo check:** run with `NS_SILO=0` and with the silo; outputs within the selftest tolerances. For the variant,
  compare with `NS_SILO_VARIANT=none`.
- **Gate:**
  - add `llm/deepseek41` (and `llm/deepseek41#spec` with the drafter) to tooling/gate-baselines.json: greedy `llm generate
    --temp 0 --top 3`, pp/tg regexes as `llm/inkling2`;
  - record on the base, then gate the head on this card with `NS_GATE_HOST=local NS_GATE_GPUS=<id>
    NS_GATE_PATHS=<baseline path>=<local path> tooling/gate.sh <base> <head> llm/deepseek41` (`NS_GATE_RECORD=1` for the
    first record);
  - commit the baseline keyed by the id `nextcuda silo` prints for this card;
  - a variant PR needs its own baseline on a matching card (CONTRIBUTING.md:100-106).

## 8. State of the port

**Phase 1 (done, 2026-12-14).**

- `llm/deepseek41` reads the file and checks it: hyper-parameters, every tensor's shape, each layer's role (compressor,
  indexer, candidate source, rows from / top-k from), expert types, Engram constants, the DSpark drafter beside it.
- `nextcuda llm info <shard 1>` prints the memory plan from what the device reports and /proc/meminfo:
  - dense weights on the card;
  - the routed experts split over VRAM, page-locked RAM and the file;
  - the Engram table in the file.

  On this machine, at a 64K context, the plan is:

  | tier | experts |
  |---|---|
  | VRAM | 8.4 GiB |
  | page-locked RAM | 109 GiB |
  | file | 5.6 GiB |

  A token routes 2.06 GB of experts.
- The kernels are `kernels/llm/deepseek41/ds41_std.cu` (decoders and products) and `ds41.cu` (the rest of the
  layer).
  - `kernels/llm/deepseek41/test` checks every expansion bit-exact against ggml-quants.c on real and made-up blocks,
    and every other kernel against double.
  - `nextcuda llm kernels <shard 1>` checks the products on the file's own matrices.
- The Engram hash is a port of `engram_hash` with tests, including the sequence start and DEAD tokens.

**Phase 2 (in progress).**

Done:
- The forward pass (`forward.rs`): sessions, the layer of section 1 on these kernels, the router on the host, rollback
  inside the last chunk.
  - Expert store (`store.rs`): a VRAM cache over page-locked RAM slots, filled by O_DIRECT reads of the file.
  - Engram rows are read from the file.
- CPU expert products (`cpu/`, from glm5next): IQ2_XXS, IQ2_XS and MXFP4 on AVX-512; IQ1_M plain. Rows of an odd number of
  256-blocks (2304) are handled. `nextcuda llm kernels` checks the CPU decoders against the card's: same bits.
- The DSpark drafter (`forward/draft.rs`).
  - Features are injected after every target chunk.
  - Its MXFP4 experts sit in page-locked host memory and are multiplied by the CPU.
  - Blocks use the anchor's window plus the whole block (non-causal), then the greedy Markov head and the confidence.
  - Options: `draft-max` (3), `draft-p-min` (0), `cpu-threads`.
- The llama.cpp reference: `reference/deepseek41/{build,run}.sh`, `to_check.py` (a dump as `llm check` reads it) and
  `compare.py`.

Results on a stand-in file (the real shards 1, 2 and 6, zeros elsewhere) with the real drafter:
- spec-check: 2-, 3- and 5-row verify passes bit-exact.
- Drafted greedy text equals undrafted. A block takes about 15 ms, 6.5 ms of it in host experts.
- `llm check` against llama.cpp (CPU):
  - Layers 0-22 agree within 1.4e-6.
  - The first real attention products differ by about 6e-3, because llama.cpp's CPU products quantize activations to
    8 bits. The experts chosen are still the same.
  - That noise flips near-tied experts from layer 24 on.

To do:
- Greedy tokens, `llm check` and KL against llama.cpp on the real file.
- Drafter acceptance against llama.cpp's `--spec-type draft-dspark`.
- The gate baseline.
- A silo, only once phase 2 runs and is measured.

## 9. Performance plan (2026-12-15)

### Where a decode token's time goes now

Measured on the real file: RTX A5000 Laptop (16 GB), 124 GB RAM with 80 GiB of experts pinned, greedy, 15-token prompt,
103 tokens. The numbers come from the engine's own timers (`report`), not a kernel trace.

| | ms a token | from |
|---|---:|---|
| whole token (4.3 tok/s) | 232 | 23.9 s / 103 |
| `store.ensure`: experts brought to VRAM | ~200 | experts_s 25.6 s over all 104 passes |
| - of it, file reads (O_DIRECT, 16 threads) | ~60 | 5,007 reads, 43 GB, read_s 7.9 s (prompt included) |
| - of it, pinned RAM -> VRAM copies, one synchronous `DevBuf::write` an expert | ~140 | 6,461 host hits of ~5.6 MB, plus VRAM hits' bookkeeping |
| everything else: dense products, attention, indexer, compressor, mHC, head | ~55 | total_s - experts_s |
| Engram rows | ~4 | engram_s 0.43 s |

- A token routes 6 experts in each of 40 layers, about 2 GB.
  - VRAM holds 926 expert slots (~5 GB, 12% of the experts).
  - So most routed experts cross PCIe from pinned RAM, one at a time, with the GPU idle while each copy runs.
  - The rest come from the drive.
- The dense part reads 5.46 GiB a token. At this card's ~450 GB/s that is ~13 ms at best; it takes about 55 ms.

**Why the drafted verify is slower (3.4 against 4.3 tok/s, 45% of drafts accepted).**
- A 4-row verify pass routes up to 24 experts a layer instead of 6. Here it took 11,726 host copies for 103 tokens, against
  6,461 without drafts.
- Expert traffic is the bottleneck, so a pass costs ~2.3x a one-token pass while yielding ~1.6 tokens on average.
- The drafter itself is cheap: ~17 ms a block, 9 ms of it the host's MXFP4 products.
- nextsycl found the same: 55% accepted, no gain while experts are cold ("Tried, no gain" in deepseek41-unsloth.md).
- Drafts pay only once a verify pass's extra experts are cheap: resident in VRAM, or multiplied where they lie.

### What nextsycl did (docs/ports/deepseek41-unsloth.md, the `-fast` cards)

Exact, and kept:
- Read-ahead on 16 reader threads, guessing only on guesses whose measured hit rate clears `NS_DS41_FILE_AHEAD_P` 0.2.
  - Q3_K_XL tg 2.7 -> 4.4, IQ2_XXS 8.7 -> 14 tok/s.
- An expert profile (`NS_EXPERT_PROFILE`): VRAM filled with the most-used experts at load.
- The pinned tier as an LRU fed by VRAM's victims, plus decode reads with O_DIRECT (tg 8.0 -> 11.2).
  - Our store already works this way.
- A replica of part of the file on a second drive (+10%).
- Prompt chunks of 8-16K: each chunk re-reads every non-resident expert, so big chunks pay on long prompts.
  - Big chunks cost decode VRAM, though.
- Fewer launches, a device trace to find them, and register and occupancy tuning of the expert kernels.
- The dense Q8_0 products were found at the memory bound.

Approximations, only in the `-fast` cards and off by default (+2-5% perplexity, tg 12.7 -> 21):
- `COLD_SKIP` 0.2: decode leaves out a cold expert whose share of the routing weight is under 0.2.
- `DENSE_Q4K`: attention and shared-expert weights requantized to q4_K at load.
- `COLD_SKIP_PROMPT`: the same skip for prompt passes.

### The plan, and where each part belongs

Engine (exact; same text, only placement and overlap change):
1. **Route pinned-RAM experts to the CPU instead of copying them.**
   - `cpu/` already has IQ2_XXS and IQ2_XS products, and IQ1_M plain (the vector IQ1_M product is ergo's other layout,
     still to port).
   - The host multiplies the experts where they lie while the card does the shared expert and the next layer's dense
     products. ergo and glm5next work this way.
   - A layer's 6 RAM experts are ~34 MB. At this laptop's ~38-40 GB/s of RAM bandwidth (7 usable cores, AVX-512 VNNI)
     that is ~0.9 ms; over PCIe (~12.5 GB/s) it is ~2.7 ms, and the copies also evict VRAM experts.
     For 40 layers: ~36 ms a token on the host against ~110 ms of copies.
   - Exactness: the host's 8-bit activations differ from the card's f32 products (glm5next measured ~1e-2 relative an
     expert). It needs the spec-check and KL gates, and an option, like ergo's.
2. **Asynchronous copies for what still goes to VRAM.**
   - Use a copy stream with `cudaMemcpyAsync` from the pinned slots, so a layer's copies overlap its attention.
   - Drop the per-expert sync.
3. **Read-ahead** of the next layer's likely experts from the drive, gated by measured hit rates (nextsycl's
   `FILE_AHEAD_P`); and an **expert profile** to fill VRAM at load.
4. **Drafts only where they pay.**
   - Cut blocks by `draft-p-min`, or by how many of a block's extra experts are resident.
   - Measure draft-max 1-2 after 1-3, since 1-3 decide the verify cost.
   - With CPU experts the verify's extra rows share each expert read across rows (`cpu::experts` groups jobs by expert).

Silo (`kernels/llm/deepseek41/silo`, `NS_SILO=0` falls back; tuned, same math within each op's tolerance):
5. Dense products at the memory bound: ~55 ms now against ~14 ms of bytes.
   - Fused q_a/kv and gate/up products.
   - The grouped `o_a` in one launch.
   - mHC mix+pre fused.
   - Fewer launches a layer.
6. The routed-expert products from VRAM (mv_ptrs) and attend's split over the window plus top-512.

Variant `a16g48` (this card's thresholds only): VRAM reserve, prompt chunk, pinned GiB, CPU threads, the read-ahead and
draft defaults that this machine's measurements pick.

A `-fast` card (approximations, off in the exact card): cold-expert skip and dense q4_K. Both measured by perplexity and
KL against the exact card before they are offered.

**Order:** 1, 2, 3 first; they decide whether 4 pays. Then 5-6 once a per-section trace (synced timers, no
CUPTI/nsys/ncu on this machine) shows where the remaining ~55 ms goes.

### The qwen4 Ampere silo's lessons, one by one

Sources: docs/moe-decode-playbook.md, docs/perf-lessons-llamampere.md (all rounds), and the qwen4 silo
(kernels/llm/qwen4/silo/decmoe.cu, silo.h).

Machine: A5000 Laptop, ~450 GB/s VRAM; PCIe ~12.5 GB/s; RAM ~38-40 GB/s; 7 usable cores with AVX-512 VNNI.

What makes this model different from qwen4:
- qwen4 keeps nearly every expert in VRAM, so its lessons are about GPU time.
- Here ~200 of a token's 232 ms is moving experts, and only ~55 ms is GPU compute. The GPU-side lessons can win at most
  that ~55 ms (floor ~13 ms of dense bytes). Items 1-3 of the plan come first.
- The engine is f32 end to end (exact before fast). The int8 tensor-core lessons change results by ~1% relative RMS,
  so they go into the silo only, behind `_supported` and an `NS_SILO=0` fallback, and are checked against it.

Exactness rules for every row below:
- `llm spec-check` stays bit-exact (verify rows equal one-row passes).
- Every silo kernel is compared with `NS_SILO=0`:
  - greedy text, where the sum order is unchanged;
  - otherwise `llm check` per layer, plus KL against llama.cpp no worse than the engine's (mean 0.0176, top-1 94.7%).

Before / after: tok/s on the real file (greedy, 103 tokens, the `real.sh` prompt), or µs a pass as stated. "-" = not
measured yet.

| # | Lesson (source) | Applies here? | Where | Before | After |
|---|---|---|---|---|---|
| P0 | Measure first: host vs GPU time a pass, per-part GPU events, event inflation, warm vs warm (playbook "before you start") | yes. Today's split comes from `report` timers only. Add synced per-section timers (no CUPTI/nsys/ncu here) before any silo work | engine | - | - |
| P1 | MTP speculation, PIPESTOP 0.88/0.70, adaptive depth (playbook 1, 3rd round) | partly. DSpark replaces MTP and is wired in. Today drafts lose (3.4 vs 4.3 tok/s): a verify pass's extra experts are cold. Add PIPESTOP on the drafter's conf/top-1 (`draft-p-min` is the hook) and a cut by resident experts. Pays only after plan items 1-3 | engine | 3.4 drafted / 4.3 plain | - |
| P2 | Verify of 2-8 rows costs ~1 row: rows as the MMA's N (playbook 2, 3rd and 7th rounds) | yes, in spirit. The CPU expert path (plan 1) already groups jobs by expert, so rows share each read. On the card: `mv_k`/`mv_ptrs_k` read the weights once for T rows; check their cost at T = 1..5 with a microbenchmark | engine (CPU), silo (card) | - | - |
| P3 | Int8 tensor-core matvecs, activations in fragment byte order (playbook 3, 2nd round) | yes, silo only. Dense weights are Q8_0 / q-k types, f32 activations. An `mma.m16n8k32.s8` path for the dense products (q_a, kv, o_a/o_b, shared expert, head) with a per-256 activation scale. ~1% RMS, so silo, compared with `NS_SILO=0` | silo | - | - |
| P4 | Flash-decoding split-K for decode attention (playbook 4, 7th round) | yes. `attend_k` runs a (row, head) grid over window + top-512: 64 heads × 1 row = 64 blocks on 48 SMs, with one pass over up to 640 keys. Split the keys over 8-32 parts with a combine, at long context first | silo (engine if exact) | - | - |
| P5 | One CUDA graph a pass, replayed unchanged; position in device memory (playbook 5, 2nd round) | not yet. A pass is host-driven: the store picks experts on the host between layers (synchronous routing read-back). Graphs need device-side routing and expert tables first. Possible now: per-layer dense parts as graphs | engine | - | - |
| P6 | Fast-path format predicates in sync with the weight formats; log which path a layer takes (playbook 6, 5th round) | yes. Log each layer's product path (`mv_k` type, CPU or card experts, silo or not) once at load, so a silent fallback shows | engine + silo | - | - |
| P7 | Greedy argmax on the GPU (playbook 7, 2nd round) | yes, small. Each pass copies 129,280 × 4 bytes of logits per row to the host (~0.05 ms a row over PCIe plus a host scan). A 4-byte argmax read-back; draws on the GPU (9th round) after that | engine | - | - |
| P8 | Second stream inside the graph for independent work (playbook 8) | yes, as a copy stream first. Overlap expert copies with attention (plan 2) and the shared expert with routed experts. The CPU experts overlap the card's next work (plan 1) | engine | - | - |
| P9 | Expert-cache upkeep off the critical path; swaps kept, sorting only when needed (playbook 9, 3rd round) | yes. `store.ensure` sorts and evicts on the host between layers, with the GPU idle. Return early when every pick is resident; partial-sort only as many victims as needed; time it | engine | - | - |
| P10 | Radix select for the indexer's top-k (playbook 10) | yes, at long context. `topk_k` picks 512 of n compressed rows; at a 15-token prompt it is nothing. Measure at 8K/32K, then port qwen4's radix select | silo (exact: same set; ties by index) | - | - |
| S1 | Column-blocked short products (2 output rows a block) for wide, short matrices (smaller wins) | yes. The router (5120 → 384), the hc gate and mix dots are short and wide; check `mv_k`'s blocks re-reading x | engine/silo | - | - |
| S2 | Async expert copies, table updates staged and copied after the last ticket (smaller wins) | yes. This is plan item 2 | engine | - | - |
| N1 | Tried, no gain: one attention kernel over the union of verify rows' keys; HC norm folded into the next matvec; 64/128 splits, bigger buckets, split-K matvec, Q8_1 + dp4a HC gate; copy-first speculation (playbook) | skip them | - | - | - |
| L1 | Every expert in VRAM: budget the card first, spill last (lessons technique 2) | no, the model is 223 GB. What carries over is the budget order: weights, caches, scratch, then experts. The plan already does that | engine (plan.rs) | - | - |
| L2 | Expert cache following decode, with many swaps (3rd round: swaps every pass beat no swaps) | yes; the store already swaps every pass (LRU, VRAM ← pinned ← file). Tune `NS_DS41_PIN_GIB` and the VRAM slots, and add an expert profile at load (nextsycl) | engine / variant | - | - |
| L3 | Next layer's host experts staged on the copy lane during prompt passes (`NS_QW4_STAGE`) | yes. A prompt pass routes most experts every layer. Copy layer l+1's host experts while layer l computes; it needs the routing early, which the lagged mHC does not give. Stage on the guess, or overlap within a layer | engine | - | - |
| L4 | Grouped tensor-core expert GEMM for prompts (5th round) | yes, for prompt speed. Today prompt experts run through `mv_ptrs_k`. A grouped int8 MMA over IQ2 grids (decode into A fragments) | silo | - | - |
| L5 | 2048-row prompt passes when they fit (qwen35/inkling2 `CHUNK`) | partly. Bigger chunks mean fewer re-reads of cold experts (nextsycl: 8-16K). Bound by VRAM beside the experts; a variant setting | variant | - | - |
| L6 | Hyper-connection read in 2 launches (`NS_QW4_HC2`: norm folded into a split-K gate, up-mix normalizing on the fly) | yes. hc=4 here as in qwen4: `hc_dots_k` + `hc_mix_k` + `hc_pre_k` (+ rms) are 3-4 launches, twice a layer. Changes rounding, so silo | silo | - | - |
| L7 | Unfused `__fmul_rn`/`__fadd_rn` so verify rows equal one-row passes (lessons.md) | yes, already followed in ds41.cu (rope, scale). Check every new kernel's row sums against `llm spec-check` | engine + silo | spec-check 0 diffs | - |
| L8 | Replay, not re-capture; fingerprint tool (2nd round) | later, with P5 | engine | - | - |
| L9 | Draft head over a frequent-token shortlist; draft step as one graph (3rd round) | no for now. The drafter's head is small next to its host experts (9 of its ~17 ms) | - | - | - |
| L10 | Exact 5-row kernels; 4 output rows a block at 5-8 rows (8th round) | after P2, if verify is used | silo | - | - |
| L11 | Device-side sampling (9th round) | yes, after P7, for sampled requests | engine | - | - |
| Q1 | The qwen4 silo layout (silo.h: `_ok` predicate, scratch size, one entry a pass) | yes, as the template for `kernels/llm/deepseek41/silo` (`ns_ds41s_*`, `_supported`, `NS_SILO=0` fallback) | silo | - | - |
| Q2 | decmoe.cu: a decode pass's routed experts by entry (an expert's rows), weights read once for its rows, gate+up+SwiGLU in a warp, down eight lanes a row, dp4a on int8 activations with a scale a 32 | yes, as the starting copy for card-resident experts at T = 1..5. IQ2_XXS/IQ2_XS/IQ1_M grids → int8 lanes in place of E2M1. ~1e-2 relative (int8 activations), so silo; it competes with `mv_ptrs_k` + `swiglu_k` (3 launches a layer) | silo | - | - |

### Measured (2026-12-15)

The real file on this machine, the build of this branch. Benches: `~/llm/ab_bench.py` through chatwatch against
`nextcuda llm serve` (one session, ctx 16K, no drafter), the same prompts as llama.cpp's rows. tok/s.

| run | pp ~660 / 2.6K / 9.6K | tg | chat x3 |
|---|---|---|---|
| llama.cpp decode-best | 34 / 53 / 58 | 12.1 / 12.6 / 13.0 | 12.9 |
| llama.cpp balanced | 57 / 98 / 118 | 10.8 / 11.0 / 11.3 | 11.5 |
| port before host experts and async copies (a8269e5) | 11.7 / 13.3 / 10.8 | 6.7 / 6.7 / 6.5 | 7.4 |
| + host experts, async copies, staging, q8 card experts (chunk 1024, pin 88) | 35.1 / 44.3 / 41.8 | 8.7 / 8.9 / 8.8 | 10.1 |
| + prefetch, attention / dense prompt kernels, silo prompt products (chunk 1024, pin 100) | 42.9 / 46.5 / 37.5 | 10.7 / 10.7 / 10.5 | 11.5 |
| the same, `NS_WARM_PREFILL=0` | 43.7 / 57.2 / 57.6 | 10.6 / 10.9 / 10.6 | 11.5 |
| + the silo's decode products and attention (ab69889), `NS_WARM_PREFILL=0` | 42.1 / 55.4 / 51.6 | 11.9 / 12.0 / 11.9 | 12.4 |

The port's rows ran with the server's warm prefill on (`NS_WARM_PREFILL`, the default) and no prompt cache
(`--prompt-cache-mib 0`), so each reply's warm prefill is wasted work that a following request waits for, to the end of
its 1024-row pass. The server's own prompt rates in the last row: 9056 / 8900 / 9630 tokens at 53.6 / 58.6 / 56.4 tok/s,
2319 / 2710 / 2581 at 54.1 / 59.2 / 57.9 tok/s.

What each step gave (CLI runs, `chunks.sh` / `dec.sh` in the work directory):
- Host experts (plan 1) and asynchronous copies (plan 2, P8/S2): the table's second row.
  - The card's experts reproduce the host's int8 arithmetic bit for bit (`NS_DS41_EXPERT_MATH=q8`), so where an expert
    runs never changes a result; spec-check stays exact.
  - Upload share `NS_DS41_UPLOAD` 0.15 is best: 1000 tokens took 101.8 s, 105.6 s at 0.3 and 116.7 s at 0.5.
- Pinned RAM 88 -> 100 GiB: tg 8.8 -> 10.8. 106 GiB: no change over 600 tokens.
- Decode prefetch of the next layer's guessed experts (P9's neighbour): about half the guesses used.
- Prompt kernels, on a cold 2137-token prompt: 17.6 -> 23.7 (q8 tiles of up to 8 rows an expert) -> 24.8 (attention, 8
  heads a block, the same bits) -> 27.2 tok/s (dense mv, 4 rows a warp x 16 columns, the same bits).
- The silo (P3 in its prompt form): `ns_ds41s_mm`, Q8_0 / Q5_K on mma.sync with exact half quants and the activations as
  two halves. 10K prompt: 43.1 -> 48.1 tok/s. Against llama.cpp: KL 0.0175 -> 0.0158, top-1 95.7 -> 97.0%, perplexity
  2.5878 (reference 2.6009). Only passes of `NS_DS41_SILO_ROWS` (64) rows or more take it.
- Chunk 1024 against 512 (with the silo): 10K prompt 48.1 against 39.1 tok/s; decode 9.78 against 9.85 tok/s.

Tried, no gain (reverted):
- The DSpark drafter: 6.24 against 7.63 tok/s over 300 tokens, 157 of 426 drafts accepted. The verify rows' extra
  experts run on the host.
- Copying the next layer's RAM experts to the card during a prompt pass (`L3`): 10K prompt 37.9 against 43.1 tok/s.
  The copies take the slots and the copy lane that the current layer needs.
- The FFN's small arrays through a pinned ring instead of a synchronous write: no change in decode or prompt.
- A staged 16-byte-word dense mv: no change.
- AVX-512 gathers for IQ1_M's codebook (`host_rate`, 7 threads): 12.7 against 22.8 GB/s a row. Tiger Lake's gathers
  are slower than the scalar loads.
- Each decode layer's part before its FFN as a kept CUDA graph (captured each step, updated in place; P5): 8.78 against
  8.80 tok/s over 600 tokens. The host spends only ~3.5 ms a token launching that part, so the ~27 ms is the
  kernels' own time.
- `mv_k`'s piece loop unrolled by 4 (the same sums): the same stage times.
- A larger upload share for the IQ1_M layers (0.3 against 0.15): 9.56 against 9.81 tok/s over 1000 tokens.

Where a decode token goes now (pin 100, steady state, ~92 ms): dense and attention on the card ~27 ms (launch- and
latency-bound, not bandwidth); host experts ~32 ms (IQ1_M is the slow type: 24 GB/s a row against ~39 GB/s for IQ2_XXS
and IQ2_XS, in `host_rate`); placing experts ~11 ms; the rest ~20 ms. 7 and 14 host threads give the same speed.

### Decode dense kernels in the silo (2026-12-15, after merge 87efc4b)

The silo's decode kernels (`silo/dec.cu`, `silo/attn.cu`) use the engine's arithmetic, and `llm kernels` checks every
one bit for bit against the engine's. `NS_SILO=0` turns them off.
- `ns_ds41s_mv1` / `ns_ds41s_mv1_many`: one-row F32 / Q8_0 / Q5_K products with the engine's `mv_k` sums. Each lane's raw
  words are read whole. The quants become floats by the 2^23 trick (byte permute into 0x4B000000's mantissa, minus 2^23)
  in place of the quarter-rate integer conversion, and the nibble and high-bit work runs four bytes at a time. One
  launch covers o_a's 8 groups, q_a with kv, the shared gate with up, and the router with the next layer's guess.
- `ns_ds41s_attend`: `attend_k` on 512 threads a (row, head) in place of 128, for passes of 1 to 15 rows. The first 128
  threads still make the denominator the engine's way.

`NS_DS41_MV_BENCH=1` makes `llm kernels` measure layer 3's one-row products in GB/s of weights read, engine then silo.
A copy on the card runs at 416 GB/s (read + write).

| matrix | type | engine | silo |
|---|---|---|---|
| q_b 32768x1280 | Q5_K | 216-228 | 242-266 |
| o_a 8192x4096 | Q5_K | 233 | 279-299 |
| o_b 5120x8192 | Q5_K | 198-214 | 241-254 |
| shared gate / up / down | Q5_K | 144-199 | 195-235 |
| q_a / kv | Q8_0 | 266-300 / 270 | 265-303 / 286 |
| router | F32 | 350 | 338 |

Decode stage times over 300 tokens (synced timers, `dec.sh`, pin 100), `NS_SILO=0` against all of the above:

| stage | `NS_SILO=0` | silo |
|---|---|---|
| projections | 2.18 s | 1.79 s |
| attention core | 1.16 s | 0.66 s |
| output | 3.11 s | 1.91 s |
| decode rate | 7.57 tok/s | 8.01 tok/s |

That is ~7 ms a token. The gates after the change:
- the kernels check passes;
- spec-check: 0 of 22/30/40 rows differ;
- a decode step agrees with the whole prompt pass (rel err 0);
- KL against llama.cpp is 0.01579, top-1 97.0%, unchanged.

Tried, no gain:
- shared-memory row staging (proj 2.48 against 2.18 s);
- reading U pieces ahead;
- R rows a warp;
- grid-stride warps over all rows at 4, 12 or 32 blocks an SM (q_b 160-225 against 253 GB/s);
- the silo Q8_0 product, which is no faster than the engine's: the engine's is used for single matrices, the silo's
  only inside the batched launches.

### The 10K prompt drop, controlled (2026-12-15)

A replay with the same token IDs (`work/port/replay.py`, a frozen corpus) at 773 VRAM slots and pin 96, 3 alternating
pairs: decode silo on against `NS_DS41_SILO_DECODE=0`. Results:
- The 10K prompt alone took 178.57 against 178.53 s (median), with identical work counts (`NS_DS41_TRACE`) and identical
  answers. That is 56.4 tok/s, the old 57.6's level.
- Decode is 9-12% faster with the silo.

The bench's 51.6 came from that run's input: ab_bench reads the live docs tree. Single runs vary by up to 4%.

A 10K prompt is disk-bound: 507 GB read from the drive. Each 1024-row chunk reaches nearly every expert, and RAM holds
9290 of 15360.

### VRAM residency through prompt scans (2026-12-15)

A traced run (`NS_DS41_PLACE_TRACE`) was replayed offline (`work/port/sim.py`, store.rs's LRU and upload credit) at 773
slots. The model matches the real run within 1.3%. Findings:
- 99.4% of a prompt's copies are never hit again.
- A protected hot set from earlier requests (10-50% of slots) and reuse-ranked uploads both lose. They gain 1-2 points in
  the first 32 decode tokens and lose 2-4 points later: decode reuse is within the request.
- Scan-cold insertion (`NS_DS41_SCAN_COLD=1`, off by default) holds a prompt's copies through their call, then evicts
  them first. Measured in 3 alternating pairs: prompts 1.6% faster (10K 175.4 against 178.3 s, ranges apart), decode
  the same, token IDs identical.

### Prefetch waits, and probation (2026-12-15)

- Decode prefetch (`NS_DS41_PREFETCH`) waits come to 1.5–2.6 ms a token. About 1 ms of that is on guesses the layer did not take, and the p95 of a single wait is 2 ms: an async redesign would win little.
- 33–44% of the guesses are used.
- Probationary slots (`NS_DS41_PROBATION=1`, off) reclaim an unused guess first. They lost 2–4% of decode speed and read 5% more from the file: a wrong guess is often right a few tokens later.

### RAM slot size classes (2026-12-15)

Every RAM slot was the largest layer's expert size (10.25 MB, layer 39 all IQ2_XS) against an average of 8.61 MB: 16% of the pin was padding.

`NS_DS41_RAM_CLASSES` (1 to 4, default 1) works as follows:
- It cuts the layers into size classes, choosing the cut with the least padding.
- Each class gets its own slabs and LRU.
- The bytes are split in proportion to (layers in the class × slot size).

Results at 96 GiB with 3 classes:
- RAM holds 10,657 experts instead of 9,290.
- The trace replay predicted 33–43% fewer decode reads; splitting by layer at the old size alone changes nothing.
- Measured over 3 alternating pairs, identical token IDs:
  - decode +4–7% (chat1 13.21 against 12.49 tok/s);
  - 10K prompt 173.2 against 179.2 s;
  - 2.8K prompt 44.0 against 47.0 s;
  - 750 prompt 34.9 against 34.2 s;
  - 23% fewer file reads.

### The three together, with the service's settings (2026-12-15)

Setup:
- ctx 32768, prompt cache 4096 MiB, warm prefill on, VRAM by the plan (751 slots), pin 96 GiB;
- 3 alternating pairs.

Comparison: RAM classes 3 + scan-cold + read-ahead from 128 rows, against 1 class, no scan-cold, read-ahead from 32 rows. Results:
- decode 12.2–13.6 against 11.5–12.5 tok/s (+4–9%);
- 10K prompt 170.9 against 178.5 s;
- 25% fewer file reads;
- identical token IDs;
- spec-check bit-identical; KL 0.01579 and top-1 97.0%, unchanged.

The model card sets `NS_DS41_RAM_CLASSES=3` and `NS_DS41_SCAN_COLD=1`.

### Prompt passes: the expert uploads and the card's products overlapped (2026-12-15, opt-in)

The 44 s of a 10K prompt that no timer accounted for was the copy of each MoE layer's small arrays: expert pointers, tiles, rows and weights.
- `write_async` is a pageable `cudaMemcpyAsync` on the stream followed by `cudaStreamSynchronize`.
- The copy engine runs it only after that layer's ~140 expert uploads on the copy lane.
- So the host waited for every upload before starting its own experts: 41.4 of 171 s.
- The trace's new `tiles / small-copy / queue` stretches show this. They run one after another and never overlap. `NS_DS41_GPU_TIMES` with `NS_PROFILE=gpu` stamps the card's side.

What worked: three opt-in switches, all prompt passes only, same results:
- `NS_DS41_SMALL_PINNED=2`: the card reads the small arrays in place from a pinned ring, with no copy to queue behind the uploads;
- `NS_DS41_GROUP=32`: the card's experts multiplied in groups, those already resident first, then each 32 copied ones after their own copies;
- `NS_DS41_SHARED_FIRST=1`: the shared expert queued before the waits.

| Service settings, 3 alternating pairs | With the three | Without |
|---|---|---|
| 10K prompt, s | 141.9 | 173.5 |
| 2.8K prompt, s | 37.3 | 45.0 |
| Mixed 10K prompt after decodes, s | 132.7 | 156.9 |

Ablations, one run each:

| Variant | 10K prompt, s |
|---|---|
| Groups of 16 | 140.7 |
| Groups of 32 | 141.9 |
| Groups of 64 | 150.5 |
| Groups of 32 without shared-first | 146.2 |
| Zero-copy + shared-first without groups | 176.0 |

What did not work:
- A pinned copy without the host sync (`=1`) lost (177.9 s): the stream's copy still waits behind the uploads, so the products start no later than before but the host waits at the end instead.
- Decode after these faster prompts ran slower in later runs (CPU clocks lower, GPU drawing more power). The decode code is the same in both arms, so this looks like the laptop's shared power budget, not the code.

### IQ1_M without its codebook (tried 2026-12-15, not kept)

IQ1_M re-laid out at read time ("IQ1_T", 76 bytes a block of 256):
- 64 bytes of 2-bit codes (the codebook's -1 / 0 / 1, plus 1);
- IQ1_M's 8 scale bytes as they are;
- 4 bytes of delta signs.

The host product decoded it with no lookups: a word permute, a multishift and a mask, then 8 c + 1 plus the sign. It
filled the same weight vectors as `iq1m_rows`, so the products matched IQ1_M's to the bit (tested at 256 to 5120
columns, 1 to 8 rows).

`host_rate` on 14 threads, time for 6 experts:

| experts | IQ1_M | IQ1_T |
|---|---|---|
| gate, up and down IQ1_M, 1 row | 1.78 ms | 1.83 ms |
| gate, up and down IQ1_M, 4 rows | 3.30 ms | 2.94 ms |
| IQ2_XXS gate/up, IQ1_M down, 1 row | 1.55 ms | 1.49 ms |

The other types run at 35-39 GB/s, which is about RAM's speed on 14 threads. IQ1_M already reaches 26 GB/s, so
36% more bytes cancel what the lookups cost.

Decode is mostly 1 row an expert, and there it gains nothing. The 4-row gain is in prompt passes, whose host share is
small. The costs:
- every slot grows 2.7%, because the all-IQ1_M layers' experts become the largest (10.51 against 10.23 MB);
- converting runs 1.1 GB/s a thread, about 7 ms of CPU an expert read from the file.

A layout can only win below ~80 bytes a block at RAM's speed. Packing 5 trits a byte makes 64 bytes: at best ~14%
on IQ1_M experts, about 3% of a token, with a costlier decode. The patch is in the work directory
(`iq1t-relayout.patch`).

Next, by expected gain:
1. Host IQ1_M product (44 of the 120 expert matrices): its codebook lookups limit it, and gathers do not help. A
   re-layout at load (2-bit ternary codes in place of the 11-bit grid index) would make decoding pure SIMD for ~28%
   more bytes; the card's q8 product would need the same layout to stay bit-exact.
2. The dense decode products' own time: down ~7 ms a token with the silo (above). Q5_K is at 240-300 GB/s against the
   copy's 416. The rest is shexp's small matrices and the per-launch tail.
3. A grouped tensor-core expert product for prompt passes (L4). Of a 10K prompt's 142 s of FFN, the place, host and
   tail timers account for ~92 s; the card's own share is not timed yet.

Order once builds are allowed again:
1. P0 timers.
2. Plan 1-3 (CPU experts, async copies with P8/S2, read-ahead and profile with L2) and P9.
3. P1 drafts re-measured.
4. P7.
5. Then the silo: Q1/Q2, P3, L6, P4, P10, L4. Each one is measured and compared with `NS_SILO=0` before the next.

## 10. Tool calls (2026-12-18)

The chat template is `nextcuda_tok::deepseek41_chat`. A conversation with tools, tool calls or tool results is
written by DeepSeek's reference encoder, `crates/tok/src/dsml.rs`. That file is nextsycl's port of `encoding_dsv41.py`,
checked against DeepSeek's own test cases in `crates/tok/testdata/deepseek-dsml`, which are MIT licensed. It puts:
- the tools' DSML block in the system turn;
- an assistant's calls as `<｜DSML｜ calls>` blocks;
- tool results as `<tool_result>` in the next user turn, in the order of the calls;
- the effort as its numeric budget. Off and the default effort do not think, as without tools.

A conversation without any of these keeps the plain `deepseek4_chat` prompt, byte for byte. The test
`deepseek41_chat_is_the_old_prompt_without_tools` checks that, and the replay chats' ids matched r17's on all 14 rows
(tools1).

The server turns a reply's DSML block into OpenAI `tool_calls`, several calls a reply. Each argument is typed by the
tool's schema. A streamed answer holds back the text that could start a block. The card sets `tools: true`.

Through the API (tools1, `tooltest.sh`):
- One request with two tools gave four calls: the weather and the time for Paris and for Tokyo, with `days` typed as an
  integer.
- Streamed, the same calls arrived in one `tool_calls` chunk, with `finish_reason` tool_calls.
- The follow-up with the four results answered from them.

## 11. Pictures (2026-12-18)

AtomicChat's projector `mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf` (llama.cpp's clip, projector `deepseek41v`: a 32-block ViT of 1024
with 2-D RoPE, then a 3 x 3 unfold and a two-layer GELU aligner to 5120) is read straight from the GGUF; opt-in with
`NS_DS41_VISION` (the card sets it). The design is nextsycl's:

- `<｜deepseek_image｜>` in the prompt becomes a span of picture ids past the vocabulary, `[start] ([row] x w, [newline]) x h [end]`
  (h x (w + 1) + 2 positions); the server's picture ids carry the picture's key and the place in it. The span's embedding rows are
  written over the placeholders' after the token embedding.
- Picture positions route with `blk.N.exp_probs_b_vl.bias` in place of `exp_probs_b` (routing is on the host, so this is per row),
  take nothing from the Engram (their n-grams are dead and their rows zeroed), and never take the GPU decode path.
- The plan and pixels are the model's processor's (`image_processor.py`): up to 544² pixels at least, sides ceiled to 14, the
  1,024-position cap solved as the processor does, PIL's bicubic `ImageOps.pad` on gray 127, `(x/255 - 0.5)/0.5` rounded to bf16.
- The tower runs in float32 on the card (cuBLAS SGEMM, no TF32; `kernels/llm/deepseek41/vision.cu` for bf16 widening, biases, the
  ViT RoPE, softmax and SiLU), attention a block of query rows at a time, entirely inside the prompt arena: its weights (0.97 GB,
  BF16) are held in host memory for `NS_DS41_VISION_IDLE_S` (300 s) and copied a block at a time into the arena; nothing stays on
  the card and the 751 expert slots are untouched. Rows are kept for the last 8 pictures, so a picture sent again costs nothing.
- The server takes an OpenAI `image_url` (data URL), an Anthropic `{type: image, source: {type: base64, ...}}` part, and an Ollama
  style `images` array on a message, on the one chat route.

Parity, against llama.cpp's mtmd (`reference/deepseek41/ds41-vis-ref.cpp`, the CPU, the projector made F32 first since the CPU's
products round activations to a BF16 weight's type, plain attention, `image_max_tokens` 1024 as the processor's cap; mtmd's default
memory cap is 940 positions): two PNGs (2875 x 1500 RGBA, 948 positions; 1280 x 800, 642) have identical patches, the ViT output
within 1.5e-5 relative and the rows within 9e-6. A JPEG differs in its decoded pixels (llama.cpp decodes with Wuffs), 6e-3 in
the patches, 7e-2 in the rows (cos 0.997); the answers read it the same.

Time a picture (ViT and aligner): 1.6 s at 35 x 46 patches (0.4 s of it reading the weights the first time), 2.3 s at 58 x 92,
4.8 s at 66 x 126. Answers (AtomicChat tested pictures on AD-MXFP4 only; here on IQ2_XXS): a 1969 newspaper front page read word
for word (headline, date, edition, price), ggml's matmul layout diagram described right (C^T = A B^T against C = B A^T, the ne
labels, row- against column-major), a browser screenshot read in detail.

## 12. Drafts from the conversation: echoes (2026-12-26, opt-in)

DeepSeek has no MTP block, and the DSpark drafter lost (37-47 % of its drafts right against a break-even of ~55 %), so
until now every decode step was one row. `NS_DS41_ECHO=1` drafts from the conversation itself: where the context's last
tokens stood before and what followed them there (glm5next's echo index, `echo.rs`: every pair of neighbouring tokens and its
places; each earlier place of the last pair votes for the token after it by its match's length squared; museglimmer's
`tree::Echo`, after Sneo, MIT). A step drafts only when the match is long (`NS_DS41_ECHO_MIN`, default 12 tokens) and holds
at least half the votes (`NS_DS41_ECHO_SHARE`), up to `NS_DS41_ECHO_MAX` (default 5, at most 7: a verify pass is 8 rows at
most). The verify pass and its acceptance are the drafter's: one draw of the sampler a committed row, the pass rolled back
behind the first draft that differs. So the text is the same with and without echoes; they only change how many tokens a
pass keeps. The index lives in the decoder, made from the session's tokens at its first step and kept in step with them
(a rollback trims it, a new conversation makes it again), so the server, checkpoints and the prompt cache need nothing new.

Bench support: `NS_DS41_ECHO_SEQ` gives each new decoder the next setting of a list (`0` or MIN:MAX:SHARE), so that
`llm generate --prompt-files A,A,...` runs echo off and on in one load; `--ids-out F` writes each prompt's ids to `F.N` there,
and `--seed S` starts each prompt's sampler afresh. `NS_DS41_ECHO_STATS=1`: a line a generation (steps, steps with echoes,
echoes kept). `llm spec-check --rows A-B` checks every width from A to B in one load.

Checks (2026-12-26, the installed settings: no drafter, chunk 1024, every keeper flag, `--ctx 32768`):

- Verify passes of 2 to 8 rows against one-row decode (`spec-check --rows 2-8`), every row's logits: bit for bit at a short
  prompt (40 tokens, 1,232 rows) and after a ~9K-token prompt (p10k, 24 tokens, 672 rows; `NS_DS41_RESERVE_MIB=800` there: with 300
  spec-check's own plan, 2 sessions of exactly the prompt, ran out of VRAM by 11 MB - not seen with the server's plan).
  `--replay` (passes undone by rollbacks): 0 of 40 steps differ.
- Echo off and on in one load, every generation's ids against the first of its prompt: equal on all 2 edits, 5 chats and
  the 9K-token copy, greedy and sampled (temperature 1, top-p 0.95, seed 7): 25 + 25 chat and 10 + 10 edit comparisons, 3
  long-copy ones, and the reruns: 106 comparisons in all, every one equal.
- Unit tests 32 of 32 (the echo index's 6 among them), architecture 19 of 19.

Cost of a verify pass by rows (`--rows-bench`, ctx 32768): 79 / 134 / 152 / 169 / 192 / 233 / 265 / 312 ms for 1 to 8 rows.
The second row costs most (55 ms: a pass of more than one row leaves the one-row paths - RECENT8's VRAM admission, the
host's inline experts, the next layer's prefetch), each one after it 20 to 45 ms (its own experts from RAM). So a 6-row
pass that keeps all its echoes (5.9 tokens on edits) runs at ~25 tokens/s against 12.7 a row.

Speed, tokens/s of decode (prompt time apart); echo off and on alternate in one load in mirrored order (off, 12:5, 8:7, 8:7,
12:5, off), because the machine's speed drifts from process to process (power shared with the card, the page cache: a
plain process anywhere from 9.5 to 14 tokens/s) and within one. MIN:MAX are NS_DS41_ECHO_MIN and _MAX.

Edits (an ~1,300-token Python file with a rename and a docstring, an ~1,400-token Rust file with a rename; the whole file
back; 5,410 tokens a setting):

| | off | echo 12:5 | echo 8:7 |
|---|---|---|---|
| greedy, each prompt's first generation a warm-up not counted | 11.64 | 16.70 (+43 %) | 17.38 (+49 %) |
| greedy (another session's build ran during part of it) | 13.32 | 18.35 (+38 %) | 18.98 (+42 %) |
| sampled, temperature 1, seed 7 | 9.67 | 14.42 (+49 %) | 15.13 (+56 %) |
| steps with echoes | - | 69 % | 72 % |
| echoes kept | - | 98.5 % (4,186 of 4,250) | 96.6 % (4,492 of 4,650) |

A copy out of a 9,016-token prompt (its last 60 lines with a word replaced; 273 tokens, greedy): off 13.04 and 14.40, 12:5
20.12 and 19.93 (+45 %), 214 of 215 echoes kept, 73 % of the steps.

Chat (the template's default effort; facts, chat_bread, code_py, and in the sampled and first greedy runs chat_trip and
math too; 400 tokens each):

| | off | echo 12:5 | echo 8:7 |
|---|---|---|---|
| greedy, warm-up not counted (3 prompts, 1,860 tokens a setting) | 10.66 | 11.12 | 11.16 |
| greedy (5 prompts; the build ran during part of it) | 10.11 | 10.88 | 10.66 |
| sampled, temperature 1, seed 7 (5 prompts) | 9.81 | 10.63 | 10.54 |
| steps with echoes | - | 0.1-0.3 % | 0.1-1.0 % |
| echoes kept | - | 0-56 % (34 of 90 in all) | 23-57 % (140 of 452 in all) |

Echoes come in at most 1 % of chat's steps, so chat is as fast as without them. The differences in that table are the
order of the runs: the off runs stand at the ends of each prompt's group, and a prompt's first generation is slow while the
VRAM placement moves to its experts (facts: 6.1 tokens/s for the warm-up, then 13.07 / 13.00 / 13.00).

Not done here: GLM's units (a pass's rows in two groups one behind the other, so the host's experts of one overlap the
card's work of the other: glm5next gained 4 % -> 15 % on edits from it) need a row pipeline that deepseek41 does not have.
The larger lever is the second row's 55 ms: passes of 2 to 8 rows taking the one-row paths (RECENT8's admission, inline
host experts, the prefetch) would make every echo step cheaper.

## 13. Draft checks on few-row products (2026-12-26, opt-in)

An echo step is a verify pass of up to 6 rows (5 echoes and the committed row), so with echoes on, the cost of a pass of
2 to 8 rows decides the edits' speed. Section 12 measured 79 / 134 / 152 / 169 / 192 / 233 / 265 / 312 ms for 1 to 8
rows. This round finds where those extra milliseconds go and puts the dense half of the work on few-row silo kernels with
the same bits.

### Where a few-row pass's time goes

`Times::by_rows` counts, for each pass of 1 to 8 rows, its wall time, its layers, FFN, experts, the store's `place`, the
host's products, the card's wait, and the store's uploads, host products and demand reads. With `NS_DS41_STAGE_TIMES=1` it
also counts the six stages. `report()` prints it, also after `llm generate --prompt-files`. The figures below come from
`--rows-bench` on code_py (ctx 32768, the installed settings), in ms a pass:

| rows | pass | FFN | host products (ms) | card wait | uploads | host products | demand reads |
|---|---|---|---|---|---|---|---|
| 1 | 78.2 | 71.6 | 37.5 | 19.8 | 24.8 | 112 | 1.1 |
| 2 | 107.6 | 100.8 | 51.3 | 33.3 | 26.3 | 148 | 2.5 |
| 4 | 162.3 | | 59.1 | 52.2 | | 171 | |
| 6 | 205.9 | | 82.2 | 73.3 | | 245 | |
| 8 | 264.3 | | 130.1 | 85.3 | | 384 | |

`card` is the wait for the router's read-back: the card's attention-side work, plus the last layer's experts if they are
still running. Stages, with a sync at each (ms a pass):

| rows | mixes | projections | compressor+indexer | core | output | FFN |
|---|---|---|---|---|---|---|
| 1 | 2.91 | 5.53 | 1.07 | 3.43 | 6.24 | 55.3 |
| 2 | 3.51 | 8.57 | 1.20 | 6.35 | 13.01 | 70.1 |
| 4 | 4.24 | 12.15 | 1.61 | 10.28 | 19.61 | 120.5 |
| 8 | 5.49 | 19.18 | 2.30 | 19.19 | 32.31 | 212.8 |

Two causes:

- **The host's experts.** Each extra row brings its own experts: 2.8 host experts a layer at 1 row, 6.1 at 6 rows. Each
  costs ~0.33 ms, so this cost follows the number of distinct experts. Rows that share an expert already read it once
  (`expert_rows` groups the jobs by expert, up to 8 rows a read).
- **The card's dense work.** A pass of more than one row left the silo. Its products fell to the engine's `mv_k<T, NC>`,
  which reads the weights once but with byte loads and nothing read ahead. `o_a` ran as 8 launches, and the routers, q_a/kv
  and the shared expert's gate/up as separate launches. The attention read each key row once for every two heads. At 2
  rows the output stage cost 2x its one-row time, the projections 1.5x, and the attention 1.85x.

### What changed

All of it is behind `NS_DS41_ROWS_SILO=1` (default off) and keeps the same bits:

- **`ns_ds41s_mvn_many`** (silo dec.cu) runs up to 8 products of 2 to 8 columns in one launch. A warp takes 1, 2 or 4
  matrix rows (by the columns: `NS_DS41S_MVN_R`). Each row's raw words are decoded once for all the columns. Every
  (row, column) sum is `mv1_k`'s and `mv_k`'s bit for bit: a lane's 8 `fmaf` in order, the pieces in order, the xor tree.
  `mv()`, `mm_pair` (q_a+kv, the shared expert's gate+up), `o_a`'s 8 groups and both routers use it for passes of 2 to 8
  rows.
- **`ns_ds41s_attend_rope` takes 4 heads a block** (`attendx_k<4>`, already one of `NS_DS41_MV_BENCH`'s variants; window +
  top-k at most 1024). Passes of `NS_DS41_ROWS_HG4` rows or more (default 3) use it, so each key row is read once for 4
  heads. One-row passes keep 2 heads a block (`NS_DS41_ATT_PAIR`): at one row, 4 heads a block would leave the card's SMs
  idle.
- `NS_DS41_ROWS_SEQ=0,1,...` sets the switch for each decoder in turn, for benches that compare off and on in one load.

Tried and not kept:

- Reading pieces ahead (`NS_DS41S_MVN_U=2`) was slower at 4 to 8 columns: 168 registers at 8 columns x 4 rows.
- Activations through shared memory (`mvs_k`, `NS_DS41S_MVN_SMEM`) read x from L2 once a block instead of once a warp.
  It was slower at 3 to 6 columns (6 rows 175.4 against 170.5 ms) and faster at 8 (226.3 against 234.6). It stays in the
  code, default off.
- `NS_DS41_ROWS_HOST=1` makes a few-row pass's host experts use `NS_DS41_CPU_TILE` parts. It saved 1-2 ms of host time a
  pass, within the pass's noise.

Stages with everything on (ms a pass, with a sync at each):

| rows | mixes | projections | compressor+indexer | core | output | FFN |
|---|---|---|---|---|---|---|
| 2 | 3.20 | 6.32 | 1.19 | 6.26 | 8.56 | 69.5 |
| 4 | 3.89 | 7.64 | 1.57 | 9.19 | 12.54 | 119.5 |
| 6 | 4.41 | 10.49 | 2.05 | 9.99 | 17.23 | 137.1 |
| 8 | 5.00 | 12.29 | 2.32 | 13.90 | 20.37 | 177.7 |

At 6 rows the dense stages now take 44 ms and the FFN 137 ms. Of the FFN, the host's distinct experts take ~80 ms and the
store's place ~17 ms; place grows with the demand reads of experts that are in neither RAM nor VRAM.

Checks (2026-12-26, the installed settings + `NS_DS41_ROWS_SILO=1`, `--ctx 32768`):

- **Verify passes of 2 to 8 rows against one-row decode** (`spec-check --rows 2-8`, every row's logits) were bit for bit at
  a short prompt (40 tokens, 1,232 rows) and after the ~9K-token prompt (p10k, 24 tokens, 672 rows,
  `NS_DS41_RESERVE_MIB=800`). They were checked again after each change: few-row products, 4 heads a block, shared memory.
  `--replay` (passes undone by rollbacks): 0 of 40 steps differ.
- **In one load, each prompt's decoders in turn** (echo, few-row products): (off, off), (on, off), (on, on), (on, on),
  (on, off). That is 2 edits and 3 chats (facts, chat_bread, code_py), greedy and sampled (temperature 1, top-p 0.95,
  seed 7). Every generation's ids matched its prompt's first: 50 generations, 40 comparisons, all equal.
- **The installed build** (sha 15f590f5b317f1ab; echo on, off, on), the same prompts: its ids equal the new build's on
  every prompt, greedy and sampled, so the one-row path is unchanged.
- Unit tests 32 of 32, architecture tests 19 of 19.

Cost of a verify pass by rows (`--rows-bench` on code_py, ctx 32768, ms a pass, median of 6). The processes ran in mirrored
order, off / on / on / off, 60 s apart:

| rows | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| off (13:23Z, first after 2 h of generation) | 75.0 | 133.3 | 149.4 | 170.6 | 191.1 | 228.8 | 264.5 | 308.9 |
| on (13:25Z) | 69.4 | 98.9 | 110.9 | 133.4 | 152.2 | 182.0 | 214.5 | 253.5 |
| on (13:27Z) | 69.6 | 99.4 | 111.9 | 132.5 | 152.6 | 182.8 | 213.0 | 255.1 |
| off (13:29Z) | 69.4 | 105.2 | 128.6 | 146.6 | 176.8 | 206.3 | 233.9 | 265.4 |
| off (10:40Z) | 69.7 | 104.4 | 128.2 | 146.8 | 176.4 | 206.0 | 234.5 | 265.4 |
| on (11:10Z, final settings) | 69.5 | 94.7 | 110.0 | 127.6 | 146.5 | 172.4 | 201.3 | 232.7 |

The first process after the long runs was slow, about as slow as section 12's numbers. Against the off runs next to it,
the few-row path saves 6-10 ms at 2 rows, 17-18 ms at 3, 24-34 ms at 6 and 10-33 ms at 8. The one-row pass is unchanged.

Speed, tokens/s of decode, in one load (the decoders above; echo on = the installed 12:5:0.5):

| | echo off | echo on | echo on + few-row products |
|---|---|---|---|
| edits, greedy (5,410 tokens a setting) | 14.18 (warm-up) | 19.35 | 20.66 (+6.8 %) |
| edits, sampled (t1, seed 7) | 12.40 (warm-up) | 16.37 | 17.80 (+8.7 %) |
| chats, greedy (1,860 tokens a setting) | 10.93 (warm-up) | 13.97 | 13.78 |
| chats, sampled | 9.72 (warm-up) | 12.26 | 12.48 |

Echoes ran in 68-70 % of the edit steps, and 1,006 of 1,020 were kept on edit_py. Chats had no echo steps, so their passes
are one row and the few-row path does not touch them: the chat differences are run order. The installed build in its own
processes (echo on / off / on): edits greedy 11.27 -> 15.41, sampled 11.45 -> 15.42; chats greedy 12.37 / 12.47, sampled
12.41 / 12.52. Those are lower than the new build's in-load numbers because of process drift, not the code: its ids are the
same.

### Would a drafter for chat pay now?

The question is numbers only; no drafter work was done. With one draft a step accepted at rate a, a step costs a 2-row
pass and keeps 1 + a tokens. It pays when (1 + a) / p2 > 1 / p1, so break-even is a = p2 / p1 - 1 before the drafter's own
time. On 2026-12-17 that was ~0.55 (115 ms for 2 rows). With section 12's 79 / 134 ms it was 0.70. Now, with 69.5 and
94.7-99.4 ms, it is 0.36-0.43. With two drafts (1 + a + a^2 against p3 / p1 = 1.58-1.61) it is 0.43-0.45.

The DSpark drafter kept 37-47 %. At 47 % and one draft, a step would be 1.47 x 69.5 / (94.7 to 99.4) = 1.03-1.08 x plain
decode, before the drafter's own time. At 37 % it would be 0.96-1.01 x. A drafter costing 5 ms a step leaves at most
+2.5 %. So a cheap drafter of DSpark's quality would still not pay for chat, unless it kept clearly more than ~45 % of its
drafts at almost no cost.

### Left

- **The host's distinct experts** are now half of a 6-row pass. Two things could cut that: a row pipeline like GLM's units,
  where the host's experts for one half of the rows overlap the card's work for the other half, or a placement that
  uploads more of a few-row pass's misses while the card waits on the host. `NS_DS41_UPLOAD` already does this for all
  passes; a few-row-only setting was not tried.
- **The card's expert products** of a few-row pass are still `mv_ptrs` for each (row, expert): rows that share a VRAM expert
  read it once each. Up to 6 rows this is hidden behind the host's experts.
- **The dense products** at 8 columns are still ~2x their FMA floor. Tensor cores would break that floor but would change
  the order of the sums.
