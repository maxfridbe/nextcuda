#!/bin/bash
# builds ds41-ref outside the repository against the llama.cpp image's own libraries (localhost/llamacpp:a1029209-580,
# commit a10292098) and the same commit's headers: build.sh, then run.sh. DS41_REF: where it goes; LLAMA: the checkout.
set -e
H=$(cd "$(dirname "$0")" && pwd); R=${DS41_REF:-$HOME/models/nextcuda/dsv41-iq2/work/ref}; L=${LLAMA:-$HOME/src/llama.cpp}
IMG=localhost/llamacpp:a1029209-580
mkdir -p "$R/lib"
[ "$(git -C "$L" rev-parse --short=9 HEAD)" = a10292098 ] || { echo "$L is not at a10292098"; exit 1; }
podman run --rm --entrypoint /bin/sh -v "$R/lib:/out:z" $IMG -c 'cp -a /app/*.so* /out/'
# the image is Ubuntu 22.04: its glibc, so the compiler is 22.04's too
podman run --rm --security-opt label=disable -v "$R:/ref" -v "$H:/src:ro" -v "$L:/ll:ro" docker.io/nvidia/cuda:12.9.1-devel-ubuntu22.04 \
  g++ -O2 -std=c++17 -I/ll/include -I/ll/common -I/ll/ggml/include -I/ll/vendor /src/ds41-ref.cpp -o /ref/ds41-ref \
      -L/ref/lib -lllama-common -lllama -lggml -lggml-base -Wl,--allow-shlib-undefined -Wl,-rpath,/app
# the vision tower's reference (ds41-vis-ref.cpp): mtmd's deepseek41v on the CPU
podman run --rm --security-opt label=disable -v "$R:/ref" -v "$H:/src:ro" -v "$L:/ll:ro" docker.io/nvidia/cuda:12.9.1-devel-ubuntu22.04 \
  g++ -O2 -std=c++17 -I/ll/include -I/ll/common -I/ll/ggml/include -I/ll/tools/mtmd -I/ll/vendor /src/ds41-vis-ref.cpp -o /ref/ds41-vis-ref \
      -L/ref/lib -lmtmd -lllama -lggml -lggml-base -Wl,--allow-shlib-undefined -Wl,-rpath,/app
echo "built $R/ds41-ref, $R/ds41-vis-ref"
