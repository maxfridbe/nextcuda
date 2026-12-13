#!/bin/bash
# run.sh cpu|cuda <list file> <out dir> [llama.cpp options]: ergo-ref over a list (README.md), through guard.sh: the RAM lock, a memory watchdog (and the
# GPU's, for cuda). MODEL=<first shard> (default the E100 file). DRAFT=1: the drafter over each trajectory too. The weights stay memory-mapped, so the kernel can drop them.
set -e
H=$(cd "$(dirname "$0")" && pwd); M=${ERGO_MODELS:-$HOME/models/nextcuda/ergo}; F=${MODEL:-Ergo-E100-IQ1_S-00001-of-00003.gguf}; K=$1; L=$(realpath "$2"); O=$(realpath -m "$3"); shift 3
mkdir -p "$O"
E=(-e ERGO_LIST=/list -e ERGO_OUT=/out -e ERGO_STRINGS=/src/strings.json); [ -z "$DRAFT" ] || E+=(-e ERGO_DRAFT=/m/${DRAFTER:-Ergo-dspark-Q8_0.gguf} ${DRAFT_DEBUG:+-e ERGO_DRAFT_DEBUG=$DRAFT_DEBUG})
[ -z "$AHEAD" ] || E+=(-e ERGO_AHEAD=1)
G=(); P=("$M/guard.sh"); export ERGO_CONTAINER=${ERGO_CONTAINER:-ergo-ref-$$}; [ -z "$SMALLRAM" ] || P=(); N=(-ngl 0) # SMALLRAM=1: drafts only (level 4), a run under 20 GB
if [ "$K" = cuda ]; then
  D=${NVIDIA_USERSPACE:-$HOME/nvdriver-assets/NVIDIA-580.178.04} # the driver's own libraries (libcuda, the ptx jit)
  V=${D##*-}; mkdir -p "$M/ref/cudalib"; for f in libcuda libnvidia-ptxjitcompiler libnvidia-ml; do cp -u "$D/$f.so.$V" "$M/ref/cudalib/$f.so.1"; done
  G=(--ulimit memlock=-1 --device /dev/nvidiactl --device /dev/nvidia-uvm --device /dev/nvidia0 -e LD_LIBRARY_PATH=/m/ref/cudalib);
  P+=(flock /tmp/ergo-gpu.lock); N=(); fi
exec "${P[@]}" podman run --rm --name "$ERGO_CONTAINER" --security-opt label=disable "${G[@]}" -v "$M:/m:ro" -v "$H:/src:ro" -v "$L:/list:ro" -v "$O:/out" \
  -w /src "${E[@]}" localhost/ergo-ref-build "/m/ref/build-$K/bin/ergo-ref" -m "/m/$F" \
  -c 4096 -b 4096 -ub 512 -t 7 -fa on "${N[@]}" "$@"
