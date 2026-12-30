#!/bin/bash
# run.sh MODEL LIST OUT [llama.cpp options]: ling-ref (build.sh) in the fork's image on the CPU - no card, so no GPU lock - with the
# model's directory, the list's and OUT mounted at their own paths. LING_RE, LING_GEN_RE and LING_STRINGS pass through (ling-ref.cpp says
# what they do). It maps the whole model (more than RAM: the page cache turns over): run it under the machine's RAM guard
set -e
R=${LING_REF:-$HOME/models/nextcuda/ling33-iq2s/work/ref}; IMG=localhost/llamacpp:ling33-978f60c-580
[ $# -ge 3 ] || { echo "run.sh MODEL LIST OUT [llama.cpp options]"; exit 2; }
M=$(realpath "$1"); L=$(realpath "$2"); O=$(realpath -m "$3"); shift 3
mkdir -p "$O"
E=(); for v in LING_RE LING_GEN_RE LING_STRINGS; do [ -n "${!v}" ] && E+=(-e "$v"); done
podman run --rm --name "${ERGO_CONTAINER:-ling-ref-$$}" --security-opt label=disable --network none --entrypoint /ref/ling-ref \
  -e LING_LIST="$L" -e LING_OUT="$O" "${E[@]}" -e LD_LIBRARY_PATH=/app \
  -v "$R:/ref:ro" -v "$(dirname "$M"):$(dirname "$M"):ro" -v "$(dirname "$L"):$(dirname "$L"):ro" -v "$O:$O" \
  $IMG -m "$M" -t "${THREADS:-7}" -ngl 0 -c "${CTX:-4096}" "$@"
