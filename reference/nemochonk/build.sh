#!/bin/bash
# builds nc-ref outside the repository against the llama.cpp image's own libraries (localhost/llamacpp:c6d7b7c1b-580: PR
# #35025 on #35028, the NemoChonk support) and the same commit's headers: build.sh, then run.sh. NC_REF: where it goes; LLAMA:
# the checkout.
set -e
H=$(cd "$(dirname "$0")" && pwd); R=${NC_REF:-$HOME/models/nextcuda/nemochonk-q3km/work/ref}; L=${LLAMA:-$HOME/src/llama.cpp-nemochonk}
IMG=localhost/llamacpp:c6d7b7c1b-580
mkdir -p "$R/lib"
[ "$(git -C "$L" rev-parse --short=9 HEAD)" = c6d7b7c1b ] || { echo "$L is not at c6d7b7c1b"; exit 1; }
podman run --rm --entrypoint /bin/sh -v "$R/lib:/out:z" $IMG -c 'cp -a /app/*.so* /out/'
# the image is Ubuntu 22.04: its glibc, so the compiler is 22.04's too
podman run --rm --security-opt label=disable -v "$R:/ref" -v "$H:/src:ro" -v "$L:/ll:ro" docker.io/nvidia/cuda:12.9.1-devel-ubuntu22.04 \
  g++ -O2 -std=c++17 -I/ll/include -I/ll/common -I/ll/ggml/include -I/ll/vendor /src/nc-ref.cpp -o /ref/nc-ref \
      -L/ref/lib -lllama-common -lllama -lggml -lggml-base -Wl,--allow-shlib-undefined -Wl,-rpath,/app
# the vision tower's reference (nc-vis-ref.cpp): mtmd's pixtral on the CPU
podman run --rm --security-opt label=disable -v "$R:/ref" -v "$H:/src:ro" -v "$L:/ll:ro" docker.io/nvidia/cuda:12.9.1-devel-ubuntu22.04 \
  g++ -O2 -std=c++17 -I/ll/include -I/ll/common -I/ll/ggml/include -I/ll/tools/mtmd -I/ll/vendor /src/nc-vis-ref.cpp -o /ref/nc-vis-ref \
      -L/ref/lib -lmtmd -lllama -lggml -lggml-base -Wl,--allow-shlib-undefined -Wl,-rpath,/app
echo "built $R/nc-ref, $R/nc-vis-ref"
