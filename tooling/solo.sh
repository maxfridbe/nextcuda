#!/usr/bin/env bash
# tooling/solo.sh [BINARY ...]: the single-model programs of tooling/solo-targets.txt (all, or those named), each one
# file - its card, its engine, its kernel library and silo inside - into dist/solo/. Needs nvcc (the CUDA toolkit, 12.8
# or newer for Blackwell's silo) and cargo here: the GitHub workflow runs it on Linux and on Windows (Git Bash, with
# MSVC's cl on PATH). Not the platform build (./build.sh): no toolchain image, the host's own compilers.
#   SOLO_ARCHS   the GPUs' architectures (default "80 86 89 90 120": Ampere to Blackwell, PTX of the newest)
#   CARGO_TARGET_DIR  where cargo builds (default target-solo)
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
WIN=
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) WIN=1 ;; esac
EXE=; [ -z "$WIN" ] || EXE=.exe
# a path for the programs that are not Git Bash's (cargo, the build scripts' include_bytes!): D:/a/... on Windows
native() { if [ -n "$WIN" ]; then cygpath -m "$1"; else echo "$1"; fi; }
export CARGO_TARGET_DIR=$(native "${CARGO_TARGET_DIR:-$ROOT/target-solo}")
# a program to hand out: no debug info, symbols stripped (the workspace's release keeps line tables for the GPU host's
# backtraces)
export CARGO_PROFILE_RELEASE_DEBUG=0 CARGO_PROFILE_RELEASE_STRIP=symbols
ARCHS=${SOLO_ARCHS:-"80 86 89 90 120"}
# (no web front ends inside: a single model's server is its API)
mkdir -p "$CARGO_TARGET_DIR/no-wfe" dist/solo
want=" $* "
grep -vE '^\s*(#|$)' tooling/solo-targets.txt | while read -r card bin kind silos features; do
  [ $# -eq 0 ] || case "$want" in *" $bin "*) ;; *) continue ;; esac
  [ "$silos" != "-" ] || silos=
  libs="$CARGO_TARGET_DIR/solo-libs/$kind"
  echo "==> $bin: the $kind kernels${silos:+ and silo $silos} (sm: $ARCHS)"
  (cd kernels && KINDS=$kind SILOS="$silos" ARCHS="$ARCHS" OUT="$libs" OBJ="$CARGO_TARGET_DIR/solo-obj/$kind" ./build.sh | grep -vE '^(ok|cached) ')
  echo "==> $bin: the program ($card)"
  # a fresh build of the crates that embed: the card and the libraries are read by their build scripts
  touch crates/sys/build.rs cli/solo/build.rs
  NS_SOLO_CARD="$card" NS_LIB_DIST="$(native "$libs")" NS_LIB_KINDS="$kind" NS_LIB_SILOS="$silos" NS_WFE_DIST="$CARGO_TARGET_DIR/no-wfe" \
    cargo build --release -p nextcuda-solo --no-default-features --features "$features"
  cp "$CARGO_TARGET_DIR/release/nextcuda-solo$EXE" "dist/solo/$bin$EXE"
  echo "==> dist/solo/$bin$EXE ($(du -h "dist/solo/$bin$EXE" | cut -f1))"
done
