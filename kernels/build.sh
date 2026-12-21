#!/usr/bin/env bash
# kernels/build.sh: the kernel libraries, one a kind (libnextcuda-image.so ...): each the shared part (kernels/ns: GPUs,
# memory, copies, the C ABI's core) and that kind's engines (kernels/<kind>/<arch>), built with nvcc; and the silos,
# a model's kernels tuned for it alone (kernels/<kind>/<arch>/silo/*.cu -> dist/silo/libnextcuda-<arch>.so), which its
# engine opens at load. A silo is one library for every card, per model architecture, never per card: what differs by
# card is chosen in it by what the card reports (its compute capability, its SMs), or is a variant of it - a silo's
# variants (kernels/<kind>/<arch>/silo/variants/<name>/: only the ops that differ for a class of card, variant.yml says
# which) are dist/silo/libnextcuda-<arch>@<name>.so with the manifest beside it (libnextcuda-<arch>@<name>.yml). Runs
# where nvcc is (the GPU host; tooling/deploy.sh copies the sources there).
#   ARCHS="86 120" (default: the cards of the box: sm_86 3060, sm_120 5070; + PTX of the newest)   JOBS=4
#   KINDS="llm"    only these kinds' libraries (default all)        SILOS="qwen4"   only these silos (default all)
#   Windows (Git Bash, nvcc with MSVC's cl on PATH; NS_WINDOWS=1, else from uname): nextcuda-<kind>.dll with its import
#   library, the silos linked against it (silo/nextcuda-<arch>.dll), the shared C runtime (/MD: the environment the
#   program sets reaches the kernels' getenv), the exports the C names (ns_*, nsd_*) of the objects (dumpbin)
set -euo pipefail
cd "$(dirname "$0")"
CUDA=${CUDA_HOME:-/usr/local/cuda}
NVCC=${NVCC:-$CUDA/bin/nvcc}
ARCHS=${ARCHS:-"86 120"}
JOBS=${JOBS:-4}
OUT=${OUT:-../dist}
OBJ=${OBJ:-../target/kernels}
mkdir -p "$OUT/silo" "$OBJ"
WIN=${NS_WINDOWS:-}
[ -n "$WIN" ] || case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) WIN=1 ;; *) WIN= ;; esac
# a library's file name: libnextcuda-llm.so / nextcuda-llm.dll
libname() { if [ -n "$WIN" ]; then echo "$1.dll"; else echo "lib$1.so"; fi; }

GEN=()
last=
for a in $ARCHS; do GEN+=(-gencode "arch=compute_$a,code=sm_$a"); last=$a; done
GEN+=(-gencode "arch=compute_$last,code=compute_$last")      # PTX of the newest: a newer card JITs it
# (MSVC's options with dashes: Git Bash rewrites /MD into a path)
if [ -n "$WIN" ]; then HOSTF=(-Xcompiler -MD -Xcompiler -Zc:__cplusplus -Xcompiler -permissive-); else HOSTF=(-Xcompiler -fPIC); fi
FLAGS=(-std=c++17 -O3 --use_fast_math "${HOSTF[@]}" -lineinfo "${GEN[@]}" -Ins -Ins -Idiffusion -Illm/nemotronh -Illm/qwen35)
# --use_fast_math is not on for the numerics that must match a reference: a source names its own flags below
# (MOSS-Image's silo too: it was built a card at a time without it until 2026-11-22, and its outputs stay as they were)
precise() { case "$1" in diffusion/*|llm/*|audio/*|model3d/skintokens/*|model3d/unimate/*|video/ltx2/*|image/rembg/*|image/propainter/*|image/mossimage/silo/*|video/h3/silo/*|video/cosmos3/silo/*) return 0 ;; esac; return 1; }

KINDS=${KINDS:-"llm image video audio model3d"}
# SILOS: the architectures whose silos are built (a single-model build: its model's)
silo_ok() { [ -z "${SILOS:-}" ] && return 0; case " $SILOS " in *" $1 "*) return 0 ;; esac; return 1; }
sources() {
  ls ns/*.cu diffusion/*.cu 2>/dev/null || true
  for k in $KINDS; do ls $k/*/*.cu 2>/dev/null || true; done
}
silo_sources() {
  for k in $KINDS; do
    for f in $(ls $k/*/silo/*.cu $k/*/silo/variants/*/*.cu 2>/dev/null || true); do
      a=$(echo "$f" | cut -d/ -f2); silo_ok "$a" && echo "$f"
    done
  done
}

compile() {
  f=$1; o="$OBJ/$(echo "$f" | tr / _).o"
  fl=()
  # a source named *_sm120a.cu uses Blackwell's arch-specific instructions (the FP4 MMA): sm_120a in place of sm_120 and
  # no PTX (an "a" target's code runs on that compute capability alone); its other cards get code that only traps
  a120=0; case "$f" in *_sm120a.cu) a120=1 ;; esac
  skip=0
  for a in "${FLAGS[@]}"; do
    precise "$f" && [ "$a" = "--use_fast_math" ] && continue
    if [ "$a120" = 1 ]; then
      [ "$skip" = 1 ] && { skip=0; continue; }
      [ "$a" = "-gencode" ] && { skip=1; continue; }
    fi
    fl+=("$a")
  done
  if [ "$a120" = 1 ]; then
    for a in $ARCHS; do
      if [ "$a" = 120 ]; then fl+=(-gencode "arch=compute_120a,code=sm_120a"); else fl+=(-gencode "arch=compute_$a,code=sm_$a"); fi
    done
  fi
  # an LLM source also when a header of the LLM kernels changed (nh_blocks.cuh is the block reader of both engines); any
  # source when a header or included part beside it changed (nsd.cu's .inc files: a changed one was not rebuilt before)
  hdr=
  case "$f" in llm/*) hdr=$(find llm -name '*.cuh' -newer "$o" 2>/dev/null | head -1) ;; esac
  [ -n "$hdr" ] || [ ! -f "$o" ] || hdr=$(find "$(dirname "$f")" -maxdepth 1 \( -name '*.inc' -o -name '*.h' -o -name '*.cuh' -o -name '*.hpp' \) -newer "$o" 2>/dev/null | head -1)
  if [ ! -f "$o" ] || [ "$f" -nt "$o" ] || [ ns/ns_internal.hpp -nt "$o" ] || [ -n "$hdr" ]; then
    "$NVCC" "${fl[@]}" -c "$f" -o "$o" && echo "ok   $f" || { echo "FAIL $f"; return 1; }
  else echo "cached $f"; fi
}
export -f compile precise
export NVCC OBJ ARCHS WIN
export FLAGS_STR="${FLAGS[*]}"
fail=0
for f in $(sources) $(silo_sources); do compile "$f" || fail=1; done
[ "$fail" = 0 ] || { echo "==> compile failed"; exit 1; }
# an object whose source is gone (a removed engine's, 2026-11-13) is not linked again
want=" $(for f in $(sources) $(silo_sources); do printf '%s ' "$OBJ/$(echo "$f" | tr / _).o"; done)"
for o in "$OBJ"/*.o; do
  [ -f "$o" ] || continue
  case "$want" in *" $o "*) ;; *) echo "gone $o"; rm -f -- "$o" ;; esac
done

# Windows: the link against the shared C runtime the objects were built for (/MD: msvcrt, ucrt, vcruntime; nvcc's link
# takes the static one otherwise, and their __imp_ imports stay unresolved)
WINLINK=(-Xcompiler -MD -Xlinker -NODEFAULTLIB:LIBCMT -lmsvcrt -lucrt -lvcruntime)
# Windows: a .def of the objects' defined C functions (ns_*, nsd_*: what the Rust side and the silos look up by name)
exports_def() {
  local def=$1; shift
  # (the name right after "|": a C function's own name; a C++ symbol's is mangled - ?... - with its demangled form after
  # it: the shared part's C++ helpers the silos call, ns_fail and ns_cuda, by their decorated names ?ns_...@@)
  { echo "EXPORTS"; for o in "$@"; do dumpbin //SYMBOLS "$o" | awk '/External/ && !/UNDEF/ && $3 ~ /^SECT/ { i = index($0, "| "); if (i) { split(substr($0, i + 2), w, " "); print w[1] } }'; done \
      | grep -E '^(ns|nsd)_[A-Za-z0-9_]*$|^\?ns_[A-Za-z0-9_]*@@' | sort -u; } > "$def"
  echo "$def"
}
for k in $KINDS; do
  objs="$(ls "$OBJ"/ns_*.o 2>/dev/null) $(ls "$OBJ"/${k}_*.o 2>/dev/null | grep -v '_silo_' || true)"
  # a kind with no kernels of its own is still a library when its engines run on the shared ones alone (video: H3
  # is all nsd)
  [ -n "$(ls "$OBJ"/${k}_*.o 2>/dev/null | grep -v '_silo_' || true)" ] || [ "$k" = video ] || continue
  # the shared diffusion kernels (nsd) are in every kind's library (llm's too: Qwen3.8's vision tower runs on them)
  objs="$objs $(ls "$OBJ"/diffusion_*.o 2>/dev/null || true)"
  extra=()
  if [ "$k" = image ]; then
    # MOSS-Image's text encoder is Qwen3.5 (gated DeltaNet): the llm library's qwen35 and nemotronh kernels in the
    # image library too. The library exports only its API (image.map: ns_*, nsd_* and ns_fail for the silos)
    objs="$objs $(ls "$OBJ"/llm_*.o 2>/dev/null | grep -v '_silo_' || true)"
    extra+=(-Xlinker --version-script=image.map)
  fi
  if [ "$k" = audio ] || [ "$k" = video ]; then
    # Haru-4B's language model is Qwen3.5, and so is H3's stand-in text encoder (crates/h3/src/standin.rs): the llm
    # library's qwen35 and nemotronh kernels in the audio and video libraries too
    objs="$objs $(ls "$OBJ"/llm_*.o 2>/dev/null | grep -v '_silo_' || true)"
  fi
  lib=$(libname nextcuda-$k)
  # (cuBLAS not linked: ns_cublas_lazy.cu opens it on first use)
  echo "==> linking $lib"
  if [ -n "$WIN" ]; then
    # (no version script on Windows: the exports are the C names, listed from the objects)
    extra=(-Xlinker "-DEF:$(exports_def "$OBJ/nextcuda-$k.def" $objs)")
    "$NVCC" -shared "${GEN[@]}" $objs "${extra[@]}" "${WINLINK[@]}" -o "$OUT/$lib"
  else
    "$NVCC" -shared "${GEN[@]}" $objs "${extra[@]}" -ldl -o "$OUT/.$lib.new"
    mv -f "$OUT/.$lib.new" "$OUT/$lib"
  fi
done
# (the libraries of silos built a card at a time, until 2026-11-22: no engine opens them now)
rm -f "$OUT"/silo/libnextcuda-*.sm[0-9]*.so
for d in $(ls -d */*/silo 2>/dev/null); do
  arch=$(basename "$(dirname "$d")")
  objs=$(ls "$OBJ"/$(echo "$d" | tr / _)_*.o 2>/dev/null | grep -v '_silo_variants_' || true)
  [ -n "$objs" ] || continue
  silo_ok "$arch" || continue
  lib=$(libname nextcuda-$arch)
  echo "==> linking silo/$lib"
  if [ -n "$WIN" ]; then
    # its calls into the shared part through the kind's import library (the kind: the silo's directory's parent's)
    kind=$(echo "$d" | cut -d/ -f1)
    "$NVCC" -shared "${GEN[@]}" $objs -Xlinker "-DEF:$(exports_def "$OBJ/nextcuda-$arch.def" $objs)" "${WINLINK[@]}" "$OUT/nextcuda-$kind.lib" -o "$OUT/silo/$lib"
  else
    "$NVCC" -shared "${GEN[@]}" $objs -o "$OUT/silo/.$lib.new"
    mv -f "$OUT/silo/.$lib.new" "$OUT/silo/$lib"
  fi
done
# a silo's variants: only the ops that differ, under the silo's C names - opened locally over the default silo, and
# -Bsymbolic so that within it its ops call its own; the manifest beside it (a variant without one is never taken)
want_v=" "
for d in $(ls -d */*/silo/variants/*/ 2>/dev/null); do
  d=${d%/}; name=$(basename "$d"); arch=$(basename "$(dirname "$(dirname "$(dirname "$d")")")")
  silo_ok "$arch" || continue
  objs=$(ls "$OBJ"/$(echo "$d" | tr / _)_*.o 2>/dev/null || true)
  [ -n "$objs" ] && [ -f "$d/variant.yml" ] || { echo "skip $d (no sources or no variant.yml)"; continue; }
  if [ -n "$WIN" ]; then
    # Windows: nextcuda-<arch>@<name>.dll, its calls into the shared part through the kind's import library; an op it
    # does not hold is the default silo's (Silo::symbol), a shape its op does not cover the engine's (ns_variant.hpp)
    kind=$(echo "$d" | cut -d/ -f1)
    echo "==> linking silo/nextcuda-$arch@$name.dll"
    "$NVCC" -shared "${GEN[@]}" $objs -Xlinker "-DEF:$(exports_def "$OBJ/nextcuda-$arch@$name.def" $objs)" "${WINLINK[@]}" "$OUT/nextcuda-$kind.lib" -o "$OUT/silo/nextcuda-$arch@$name.dll"
    cp "$d/variant.yml" "$OUT/silo/nextcuda-$arch@$name.yml"
    want_v="$want_v$arch@$name "
    continue
  fi
  echo "==> linking silo/libnextcuda-$arch@$name.so"
  "$NVCC" -shared "${GEN[@]}" $objs -Xlinker -Bsymbolic -o "$OUT/silo/.libnextcuda-$arch@$name.so.new"
  cp "$d/variant.yml" "$OUT/silo/libnextcuda-$arch@$name.yml"
  mv -f "$OUT/silo/.libnextcuda-$arch@$name.so.new" "$OUT/silo/libnextcuda-$arch@$name.so"
  want_v="$want_v$arch@$name "
done
# a variant whose sources are gone is not left to be taken
for f in "$OUT"/silo/libnextcuda-*@*.so; do
  [ -f "$f" ] || continue
  v=${f##*/libnextcuda-}; v=${v%.so}
  case "$want_v" in *" $v "*) ;; *) echo "gone $f"; rm -f -- "$f" "${f%.so}.yml" ;; esac
done
for f in "$OUT"/silo/nextcuda-*@*.dll; do
  [ -f "$f" ] || continue
  v=${f##*/nextcuda-}; v=${v%.dll}
  case "$want_v" in *" $v "*) ;; *) echo "gone $f"; rm -f -- "$f" "${f%.dll}.yml" "${f%.dll}.lib" "${f%.dll}.exp" ;; esac
done
ls -la "$OUT"/libnextcuda*.so "$OUT"/silo/*.so "$OUT"/silo/*.yml "$OUT"/nextcuda-*.dll "$OUT"/silo/*.dll 2>/dev/null || true
