#!/bin/bash
# builds the pinned llama.cpp with ergo-ref, outside the repository: build.sh cpu|cuda (README.md)
set -e
H=$(cd "$(dirname "$0")" && pwd); R=${ERGO_REF:-$HOME/models/nextcuda/ergo/ref}; K=${1:-cpu}
PIN=6790357d4f99d81e3ead72b4e7f64e33467d6066
mkdir -p "$R"; cd "$R"
[ -d llama.cpp ] || git clone --filter=blob:none https://github.com/ggml-org/llama.cpp
cd llama.cpp; [ "$(git rev-parse HEAD)" = $PIN ] || git checkout -q $PIN
git diff --quiet && git apply "$H/llama.cpp.patch"
podman image exists localhost/ergo-ref-build || podman build -t localhost/ergo-ref-build - <<'F'
FROM localhost/nextcuda-kernels:cuda13.1-trixie
USER root
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends cmake ninja-build python3 python3-numpy libgomp1 git
ENTRYPOINT []
F
# the cuda build needs nvml.h, which the kernels image lacks: $R/include/nvml.h, out of docker.io/nvidia/cuda:12.9.1-devel
[ "$K" = cuda ] && F="-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_CUDA_FLAGS=-I/ref/include" || F=""
podman run --rm --security-opt label=disable -v "$R:/ref" -v "$H:/src:ro" -w /ref/llama.cpp localhost/ergo-ref-build sh -c "
  cmake -G Ninja -B ../build-$K -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_TESTS=OFF -DERGO_REF_SRC=/src $F &&
  ninja -C ../build-$K -j13 ergo-ref llama-server llama-cli llama-bench"
