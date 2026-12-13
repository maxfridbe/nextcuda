#!/bin/bash
# run.sh cpu|cuda <list file> <out dir> [llama.cpp options]: ergo-ref over a list (README.md), under the RAM lock (and the
# GPU's, for cuda). MODEL=<first shard> (default the E100 file). DRAFT=1: the drafter over each trajectory too. The weights stay memory-mapped, so the kernel can drop them.
set -e
H=$(cd "$(dirname "$0")" && pwd); M=${ERGO_MODELS:-$HOME/models/nextcuda/ergo}; F=${MODEL:-Ergo-E100-IQ1_S-00001-of-00003.gguf}; K=$1; L=$(realpath "$2"); O=$(realpath -m "$3"); shift 3
mkdir -p "$O"
E=(-e ERGO_LIST=/list -e ERGO_OUT=/out -e ERGO_STRINGS=/src/strings.json); [ -z "$DRAFT" ] || E+=(-e ERGO_DRAFT=/m/Ergo-dspark-Q8_0.gguf); [ -z "$DRAFT_FROM" ] || E+=(-e ERGO_DRAFT_FROM=$DRAFT_FROM)
G=(); P=(flock /tmp/ergo-ram.lock); N=(-ngl 0)
if [ "$K" = cuda ]; then
  D=${NVIDIA_USERSPACE:-$HOME/nvdriver-assets/NVIDIA-580.178.04} # the driver's own libraries (libcuda, the ptx jit)
  V=${D##*-}; mkdir -p "$M/ref/cudalib"; for f in libcuda libnvidia-ptxjitcompiler libnvidia-ml; do cp -u "$D/$f.so.$V" "$M/ref/cudalib/$f.so.1"; done
  G=(--ulimit memlock=-1 --device /dev/nvidiactl --device /dev/nvidia-uvm --device /dev/nvidia0 -e LD_LIBRARY_PATH=/m/ref/cudalib);
  P+=(flock /tmp/ergo-gpu.lock); N=(); fi
exec "${P[@]}" podman run --rm --security-opt label=disable "${G[@]}" -v "$M:/m:ro" -v "$H:/src:ro" -v "$L:/list:ro" -v "$O:/out" \
  -w /src "${E[@]}" localhost/ergo-ref-build "/m/ref/build-$K/bin/ergo-ref" -m "/m/$F" \
  -c 4096 -b 4096 -ub 512 -t 7 -fa on "${N[@]}" "$@"
