#!/bin/bash
# builds ling-ref outside the repository against the llama.cpp fork's image's own libraries (localhost/llamacpp:ling33-978f60c-580: the
# XylolabsInc fork, branch ling-3.3, 978f60c) and the same checkout's headers: build.sh, then run.sh. LING_REF: where it goes; LLAMA: the checkout
set -e
H=$(cd "$(dirname "$0")" && pwd); R=${LING_REF:-$HOME/models/nextcuda/ling33-iq2s/work/ref}; L=${LLAMA:-$HOME/utils/llama.cpp-ling33}
IMG=localhost/llamacpp:ling33-978f60c-580
mkdir -p "$R/lib"
podman run --rm --entrypoint /bin/sh -v "$R/lib:/out:z" $IMG -c 'cp -a /app/*.so* /out/'
# the image is Ubuntu 22.04: its glibc, so the compiler is 22.04's too
podman run --rm --security-opt label=disable -v "$R:/ref" -v "$H:/src:ro" -v "$L:/ll:ro" docker.io/nvidia/cuda:12.9.1-devel-ubuntu22.04 \
  g++ -O2 -std=c++17 -I/ll/include -I/ll/common -I/ll/ggml/include -I/ll/vendor /src/ling-ref.cpp -o /ref/ling-ref \
      -L/ref/lib -lllama-common -lllama -lggml -lggml-base -Wl,--allow-shlib-undefined -Wl,-rpath,/app
echo "built $R/ling-ref"
