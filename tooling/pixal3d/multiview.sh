#!/usr/bin/env bash
# Pixal3D's multi-view flows, made once on the GPU box (no GPU, no Python): TencentARC ships the four as float32
# safetensors (22 GB). Either
#   f16: `nextcuda model3d flow-f16` stores their matrices rounded to half as the engine rounds them when it loads the
#        float32 file, and the rest in float32 as it is - the same bits on the card from 11 GB (the card pixal3d-bf16)
#   q8:  `nextcuda model3d flow-q8` stores the matrices in Q8_0, 5.9 GB (the card pixal3d)
#
#   tooling/pixal3d/multiview.sh MODELS_DIR f16|q8 [PROGRAM]     the models folder (NS_MODELS): writes pixal3d/mv/*_mv_F16.gguf
#                                                                or *_mv_Q8_0.gguf under it; PROGRAM: nextcuda's path when
#                                                                it is not in PATH
# Each download is checked by its SHA-256 and removed once converted; the results' are in the model cards.
set -euo pipefail
OUT="$1/pixal3d/mv"; prog="${3:-nextcuda}"
case "${2:-}" in f16) as=F16 ;; q8) as=Q8_0 ;; *) echo "multiview.sh MODELS_DIR f16|q8 [PROGRAM]" >&2; exit 2 ;; esac
URL=https://huggingface.co/TencentARC/Pixal3D/resolve/b0cb2e1b794cab9aa0ac38a95d794a4d9337437f/ckpts
mkdir -p "$OUT/src"
while read -r name sha; do
  [ ! -s "$OUT/${name}_$as.gguf" ] || continue
  src="$OUT/src/$name.safetensors"
  [ -s "$src" ] || { curl -fL --retry 5 -C - -o "$src.part" "$URL/$name.safetensors"; echo "$sha  $src.part" | sha256sum -c --quiet; mv "$src.part" "$src"; }
  "$prog" model3d "flow-$2" "$src" "$OUT/${name}_$as.gguf.part"
  mv "$OUT/${name}_$as.gguf.part" "$OUT/${name}_$as.gguf"
  rm "$src"
done <<'FILES'
ss_flow_img_dit_1_3B_64_bf16_mv e7ce63050e317cff70ed2c6dfcc549e668cd948c47347f31985fd4996b4ce5a6
slat_flow_img2shape_dit_1_3B_512_bf16_mv 043a0d7fc7ee81792fcb22f836c91f5aaf69f4fda15e25c38488db13dd7b77ec
slat_flow_img2shape_dit_1_3B_1024_bf16_mv 37b75c8f0f089a7e3e825dec035ac83b9c989efd14d0c8ada6a620d2be561c71
slat_flow_imgshape2tex_dit_1_3B_1024_bf16_mv 887fed6155fea44afbdab7130858984765d04a5b809b0993db0d3f0195060d86
FILES
rmdir "$OUT/src" 2>/dev/null || true
