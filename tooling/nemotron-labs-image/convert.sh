#!/usr/bin/env bash
# Nemotron-Labs-Image-30B-A3B's language model as a GGUF the nemotronh engine reads, made once on the GPU box (dev
# tooling: Python runs here, never in the service). The release is float32 safetensors (130 GB, 32 shards) of
# NemotronHForCausalLM - Nemotron 3 Nano's 30B-A3B with its vocabulary grown to 327,680 rows (196,560 picture codes and
# three framing tokens after the 131,072 text tokens) - so llama.cpp's convert_hf_to_gguf.py reads it as nemotron_h_moe
# (the rows past the tokenizer's become [PAD] tokens: the engine takes the picture codes by id), to bfloat16, and
# llama-quantize makes the Q4_K_M the card's lm role names.
#
#   tooling/nemotron-labs-image/convert.sh SRC OUT_DIR
#     SRC      the release downloaded (config.json, tokenizer.json, model-000NN-of-00032.safetensors ...)
#     OUT_DIR  where the GGUF goes (the models folder's nemotron-labs-image/)
#   env: LLAMA_CPP (~/llama.cpp: convert_hf_to_gguf.py, build-cpu/bin/llama-quantize), PY (a venv with torch, gguf,
#   transformers, safetensors), KEEP_BF16=1 keeps the intermediate bfloat16 GGUF (63 GB)
set -euo pipefail
SRC=$(cd "$1" && pwd); OUT=$2
LLAMA_CPP=${LLAMA_CPP:-$HOME/llama.cpp}
PY=${PY:-$HOME/nli-venv/bin/python}
mkdir -p "$OUT"
# the tokenizer config names a remote-code wrapper (UnitronLazyVisionTokenizer: the picture tokens by formula); the
# converter wants the plain one under it, so it reads a staging copy without the auto_map, the shards linked
STAGE=$(mktemp -d "$OUT/.stage.XXXX")
trap 'rm -rf "$STAGE"' EXIT
for f in "$SRC"/*; do ln -s "$f" "$STAGE/$(basename "$f")"; done
rm -f "$STAGE/tokenizer_config.json"
"$PY" - "$SRC/tokenizer_config.json" "$STAGE/tokenizer_config.json" <<'PYEOF'
import json, sys
c = json.load(open(sys.argv[1]))
c.pop("auto_map", None)
c["tokenizer_class"] = "PreTrainedTokenizerFast"
json.dump(c, open(sys.argv[2], "w"), indent=2)
PYEOF
BF16="$OUT/Nemotron-Labs-Image-30B-A3B-BF16.gguf"
Q="$OUT/Nemotron-Labs-Image-30B-A3B-Q4_K_M.gguf"
if [ ! -s "$BF16" ]; then
  echo "==> converting to bfloat16 GGUF"
  "$PY" "$LLAMA_CPP/convert_hf_to_gguf.py" "$STAGE" --outtype bf16 --outfile "$BF16.part"
  mv "$BF16.part" "$BF16"
fi
echo "==> Q4_K_M"
"$LLAMA_CPP/build-cpu/bin/llama-quantize" "$BF16" "$Q.part" Q4_K_M "$(nproc)"
mv "$Q.part" "$Q"
[ -n "${KEEP_BF16:-}" ] || rm -f "$BF16"
ls -la "$Q"
sha256sum "$Q"
