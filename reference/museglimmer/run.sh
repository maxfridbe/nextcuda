#!/bin/bash
# run.sh MODEL LIST OUT [llama.cpp options]: mg-ref (build.sh) in the llama.cpp image on the CPU - no card - with the model's
# directory, the list's and OUT mounted at their own paths. MG_RE, MG_GEN_RE and MG_STRINGS pass through (mg-ref.cpp says
# what they do). It maps the whole model (13 GB): run it under the machine's RAM guard.
set -e
R=${MG_REF:-$HOME/models/nextcuda/muse-glimmer/work/ref}; IMG=localhost/llamacpp:a1029209-580
[ $# -ge 3 ] || { echo "run.sh MODEL LIST OUT [llama.cpp options]"; exit 2; }
P=$1; L=$(realpath "$2"); O=$(realpath -m "$3"); shift 3
mkdir -p "$O"
E=(); for v in MG_RE MG_GEN_RE MG_STRINGS; do [ -n "${!v}" ] && E+=(-e "$v"); done
V=(); for d in $( (dirname "$(realpath "$P")"; dirname "$L") | sort -u); do [ "$d" = "$O" ] || V+=(-v "$d:$d:ro"); done
taskset -c 0-6,8-14 podman run --rm --name "${ERGO_CONTAINER:-mg-ref-$$}" --security-opt label=disable --network none --entrypoint /ref/mg-ref \
  -e MG_LIST="$L" -e MG_OUT="$O" "${E[@]}" -e LD_LIBRARY_PATH=/app \
  -v "$R:/ref:ro" "${V[@]}" -v "$O:$O" \
  $IMG -m "$(realpath "$P")" -t 7 -ngl 0 -c 4096 "$@"
