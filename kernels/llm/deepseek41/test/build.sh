#!/usr/bin/env bash
# build.sh: check.cpp against the llm kernel library and ggml's own dequantizers (llama.cpp's ggml-quants.c, built with
# -ffp-contract=off: each operation rounded as written, the reference the GPU's expansions match bit for bit).
#   LLAMA=<llama.cpp checkout> DIST=<dir of libnextcuda-llm.so> OUT=<dir> kernels/llm/deepseek41/test/build.sh
# In the kernels' container (nvcc's image has gcc): the binary goes to OUT with the library beside it, found first (an
# RPATH, not a RUNPATH: a library path that holds an installed libnextcuda-llm.so does not shadow it).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${LLAMA:?the llama.cpp checkout}" "${DIST:?the directory of libnextcuda-llm.so}" "${OUT:?where the binary goes}"
mkdir -p "$OUT"
gcc -O2 -ffp-contract=off -std=c11 -DNDEBUG -I"$LLAMA/ggml/include" -I"$LLAMA/ggml/src" -I"$LLAMA/ggml/src/ggml-cpu" -c "$LLAMA/ggml/src/ggml-quants.c" -o "$OUT/ggml-quants.o"
gcc -O2 -c "$here/ggml_stub.c" -o "$OUT/ggml_stub.o"
cp "$DIST/libnextcuda-llm.so" "$OUT/"
g++ -O2 -std=c++17 -ffp-contract=off -I"$here/.." "$here/check.cpp" "$OUT/ggml-quants.o" "$OUT/ggml_stub.o" -L"$OUT" -lnextcuda-llm -Wl,--disable-new-dtags,-rpath,'$ORIGIN' -lm -o "$OUT/check"
echo "built $OUT/check"
