#!/usr/bin/env bash
# Xylolabs' NVFP4 checkpoint of Nemotron-Labs Cascade-3 (ModelOpt: the 5,888 routed experts' matrices NVFP4 - E2M1 in
# blocks of 16 with an FP8 E4M3 scale each and a float32 weight_scale_2 a matrix; everything else bfloat16) as a GGUF the
# nemotronh engine reads, made once on the GPU box (dev tooling: Python runs here, never in the service). llama.cpp's
# convert_hf_to_gguf.py (6afa9a3) repacks the experts into ggml's NVFP4 blocks with their scales as ffn_*_exps.scale
# (the input_scale tensors are written too and not read: the engine's activations are 8-bit, W4A8) and writes the
# bfloat16 tensors as Q8_0 (--outtype q8_0: 2.2 GiB, not 4.4 - room for experts on a 12 GB card).
#
#   tooling/nemotron-labs-cascade-3/convert-nvfp4.sh SRC OUT_DIR
#     SRC      the repository downloaded (hf download Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4 --revision
#              302439fd26b8a5fd845969037ca078ecada93ab8: config.json, hf_quant_config.json, tokenizer files, 5 shards)
#     OUT_DIR  where the GGUF goes (the models folder's nemotron-labs-cascade-3/)
#   env: LLAMA_CPP (~/llama.cpp: convert_hf_to_gguf.py and its gguf-py), PY (a Python with torch, numpy, safetensors)
set -euo pipefail
SRC=$(cd "$1" && pwd); OUT=$2
LLAMA_CPP=${LLAMA_CPP:-$HOME/llama.cpp}
PY=${PY:-python3}
mkdir -p "$OUT"
G="$OUT/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4.gguf"
(cd "$LLAMA_CPP" && "$PY" convert_hf_to_gguf.py "$SRC" --outtype q8_0 --outfile "$G.part")
mv "$G.part" "$G"
ls -la "$G"
sha256sum "$G"
