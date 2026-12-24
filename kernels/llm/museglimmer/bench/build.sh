#!/bin/bash
# build.sh [sm_XX [NVCC ARGS]]: the product bench (mvbench.cu, which compiles mg_mv.cu in), linked against the repo's
# dist/libnextcuda-llm.so for the products it compares with (nemotronh's decode products, qwen35's tile products).
# sm_86 when no architecture is given. Run it where nvcc is (here: the localhost/nextcuda-kernels image).
set -e
cd "$(dirname "$0")"
R=$(cd ../../../.. && pwd)
arch=sm_86
case "$1" in sm_*) arch=$1; shift ;; esac
nvcc -std=c++17 -O3 -arch="$arch" -I"$R/kernels/ns" -I"$R/kernels/llm/nemotronh" -I"$R/kernels/llm/museglimmer" \
  mvbench.cu -o mvbench -L"$R/dist" -lnextcuda-llm -Xlinker -rpath="$R/dist" "$@"
