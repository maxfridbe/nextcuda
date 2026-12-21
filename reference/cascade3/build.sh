#!/bin/bash
# builds c3-ref against a llama.cpp checkout built with CUDA (LLAMA: the checkout, its build/ made by cmake with
# -DGGML_CUDA=ON; 6afa9a3 was used), outside the repository: C3_REF (default ~/cascade3-scratch/ref).
set -e
H=$(cd "$(dirname "$0")" && pwd); L=${LLAMA:-$HOME/cascade3-scratch/llama.cpp}; R=${C3_REF:-$HOME/cascade3-scratch/ref}
mkdir -p "$R"
g++ -O2 -std=c++17 -I"$L/include" -I"$L/ggml/include" "$H/c3-ref.cpp" -o "$R/c3-ref" \
    -L"$L/build/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$L/build/bin"
echo "built $R/c3-ref"
