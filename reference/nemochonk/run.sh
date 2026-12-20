#!/bin/bash
# run.sh MODEL LIST OUT [llama.cpp options]: nc-ref (build.sh) in the llama.cpp image on the CPU - no card, so no GPU lock -
# with the model's directory, the list's and OUT mounted at their own paths. NC_RE, NC_GEN_RE and NC_STRINGS pass through
# (nc-ref.cpp says what they do). It maps the whole model: run it under the machine's RAM guard.
set -e
R=${NC_REF:-$HOME/models/nextcuda/nemochonk-q3km/work/ref}; IMG=localhost/llamacpp:c6d7b7c1b-580
[ $# -ge 3 ] || { echo "run.sh MODEL LIST OUT [llama.cpp options]"; exit 2; }
P=$1; L=$(realpath "$2"); O=$(realpath -m "$3"); shift 3
mkdir -p "$O"
E=(); for v in NC_RE NC_GEN_RE NC_STRINGS; do [ -n "${!v}" ] && E+=(-e "$v"); done
V=(); for d in $( (dirname "$(realpath "$P")"; dirname "$L") | sort -u); do [ "$d" = "$O" ] || V+=(-v "$d:$d:ro"); done
podman run --rm --name "${ERGO_CONTAINER:-nc-ref-$$}" --security-opt label=disable --network none --entrypoint /ref/nc-ref \
  -e NC_LIST="$L" -e NC_OUT="$O" "${E[@]}" -e LD_LIBRARY_PATH=/app \
  -v "$R:/ref:ro" "${V[@]}" -v "$O:$O" \
  $IMG -m "$(realpath "$P")" -t 7 -ngl 0 -c 16384 "$@"
