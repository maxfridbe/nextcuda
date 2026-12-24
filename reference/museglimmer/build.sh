#!/bin/bash
# builds mg-ref outside the repository against the llama.cpp image's own libraries (localhost/llamacpp:a1029209-580, which
# knows muse-glimmer and dflash) and the same commit's headers: build.sh, then run.sh. MG_REF: where it goes; LLAMA: the checkout.
set -e
H=$(cd "$(dirname "$0")" && pwd); R=${MG_REF:-$HOME/models/nextcuda/muse-glimmer/work/ref}; L=${LLAMA:-$HOME/src/llama.cpp}
IMG=localhost/llamacpp:a1029209-580
mkdir -p "$R/lib"
[ "$(git -C "$L" rev-parse --short=8 HEAD)" = a1029209 ] || { echo "$L is not at a1029209"; exit 1; }
podman run --rm --entrypoint /bin/sh -v "$R/lib:/out:z" $IMG -c 'cp -a /app/*.so* /out/'
# the image is Ubuntu 22.04: its glibc, so the compiler is 22.04's too
podman run --rm --security-opt label=disable -v "$R:/ref" -v "$H:/src:ro" -v "$L:/ll:ro" docker.io/nvidia/cuda:12.9.1-devel-ubuntu22.04 \
  g++ -O2 -std=c++17 -I/ll/include -I/ll/common -I/ll/ggml/include -I/ll/vendor /src/mg-ref.cpp -o /ref/mg-ref \
      -L/ref/lib -lllama-common -lllama -lggml -lggml-base -Wl,--allow-shlib-undefined -Wl,-rpath,/app
echo "built $R/mg-ref"
