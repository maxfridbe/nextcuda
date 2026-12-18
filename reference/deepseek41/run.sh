#!/bin/bash
# run.sh MODEL LIST OUT [llama.cpp options]: ds41-ref (build.sh) in the llama.cpp image on the CPU - no card, so no GPU
# lock - with the model's directory, the list's and OUT mounted at their own paths. DS41_RE, DS41_GEN_RE and DS41_STRINGS
# pass through (ds41-ref.cpp says what they do). It maps the whole model: run it under the machine's RAM guard.
set -e
R=${DS41_REF:-$HOME/models/nextcuda/dsv41-iq2/work/ref}; IMG=localhost/llamacpp:a1029209-580
[ $# -ge 3 ] || { echo "run.sh MODEL LIST OUT [llama.cpp options]"; exit 2; }
P=$1; M=$(realpath "$1"); L=$(realpath "$2"); O=$(realpath -m "$3"); shift 3
mkdir -p "$O"
E=(); for v in DS41_RE DS41_GEN_RE DS41_STRINGS; do [ -n "${!v}" ] && E+=(-e "$v"); done
# the shards may be links into other directories: every directory they point into, read-only
V=(); for d in $( (for f in "$(dirname "$P")"/*.gguf; do dirname "$(realpath "$f")"; done; dirname "$P"; dirname "$L") | sort -u); do
  [ "$d" = "$O" ] || V+=(-v "$d:$d:ro"); done
podman run --rm --name "${ERGO_CONTAINER:-ds41-ref-$$}" --security-opt label=disable --network none --entrypoint /ref/ds41-ref \
  -e DS41_LIST="$L" -e DS41_OUT="$O" "${E[@]}" -e LD_LIBRARY_PATH=/app \
  -v "$R:/ref:ro" "${V[@]}" -v "$O:$O" \
  $IMG -m "$P" -t "$(nproc)" -ngl 0 -c 4096 "$@"
