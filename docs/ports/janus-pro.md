# Janus-Pro-7B on nextcuda

DeepSeek's Janus-Pro-7B (a unified multimodal model on DeepSeek-LLM 7B; code MIT, weights the DeepSeek Model
License) runs here two ways, both on the RTX 5070:

- **Text chat** - `janus-pro-7b-q4km` (llm, arch `llama`): mradermacher's Q4_K_M GGUF of the language model on the new
  `llm/llama` engine.
- **Text to image** - `janus-pro-7b-image` (image, arch `janus-pro`): the same GGUF writes 24 x 24 picture tokens with
  classifier-free guidance, the release's generation head / aligner / LlamaGen VQ-16 decoder (read from its first
  checkpoint shard) make the 384 x 384 picture (`image/janus`).

Not ported: Janus's picture **understanding** (its SigLIP-L encoder at 384 and the 2-layer MLP aligner into the
language model, `vision_model.*` / `aligner.*` in the release's shards): the GGUF holds the language model only, and
no picture goes in. The image card's `edit` is null and the engine refuses pictures.

## What was ported, from where

| part | here | origin |
|---|---|---|
| geometry, tensors, sessions, checkpoints | `llm/llama/src/lib.rs` (`Engine` contract) | llama.cpp's `llama` architecture as GGUF stores it |
| rotary positions on adjacent pairs (the converter permutes q / k rows) | `kernels/llm/llama/llama.cu` `ns_llama_rope` (angle in double) | ggml's rope_norm, re-done |
| decode / short-verify attention: keys split in runs of 256, a warp a key, online softmax, merged | `llama.cu` `ns_llama_attn_decode` | nextcuda's own |
| prompt attention (groups of 32 rows) | qwen35's `ns_q35_dsp_attn` | shared |
| products: decode rows Q8_1 x Q4_K / Q6_K, prompt rows on the int8 tensor cores | nemotronh's `ns_nh_mmvq`, qwen35's `ns_q35_mmq` | shared |
| token rows, RMS norm, add, half cache store, SwiGLU | nemotronh's / qwen35's | shared |
| tokenizer: `deepseek-llm` pre-tokenizer (six patterns in turn) | `crates/tok` (`DEEPSEEK_LLM_SPLITS`, transcribed from llama.cpp's source) | llama.cpp llama-vocab.cpp |
| chat format | `nextcuda_tok::janus_chat`: BOS, system (Janus's default when none) + blank line, `<\|User\|>: ..\n\n`, `<\|Assistant\|>: ..<｜end▁of▁sentence｜>`, then `<\|Assistant\|>:` | janus/utils/conversation.py (`deepseek` style); the GGUF's template adds a space after the last colon, dropped |
| picture tokens: CFG pairs in one pass, head, sampling, aligner table | `image/janus/src/lib.rs` | Janus generation_inference.py |
| VQ-16 decoder | `image/janus/src/vq.rs` on nsd + Z-Image's group norm / upsample | LlamaGen's taming decoder (Janus `vq_model.py`) |

The engine is generic for plain LLaMA-style GGUFs (heads of 128, no biases, no rope scaling); `Geometry::read` refuses
the others.

## Checks

- Tokenizer: a mixed string (spaces, contractions, digits, accents, CJK, Hangul, newlines, `<|User|>`) gives the same
  49 ids as llama.cpp's `llama-tokenize` (b8883) on this GGUF.
- Greedy text: "What is the capital of France?" -> "The capital of France is Paris."; a 2,095-token prompt summarized
  correctly; a 300-token story coherent.
- Pictures: prompts of a fox in snow, a synthwave skyline, a lighthouse: what was asked, at the release's settings
  (cfg 5, temperature 1).

## Speed (RTX 5070, Q4_K_M)

| | |
|---|---|
| decode, short context | 95 tok/s |
| decode after a 2,095-token prompt | 87 tok/s (40 before `ns_llama_attn_decode`: the shared split kernel uses one lane a query) |
| prompt | 2,000 tok/s (2,095 tokens) |
| a 384 x 384 picture | 8.1 s (576 token steps 7.8 s, VQ decode 0.3 s); load ~3 s before the first (cold ~11 s) |
| 2 / 4 pictures in one request | 11.7 s / 19.4 s (5.9 / 4.9 s a picture) |
| 512 x 512 (32 x 32 tokens) | 14.2 s - runs, but the composition falls apart (the model knows 24 tokens a row); make 384 and upscale |

Memory: text 3.9 GiB of weights + 480 KiB a token of cache (the card: 8K, ~8.3 GiB); pictures 6.5 GiB for one, 8.2
GiB peak for four.
