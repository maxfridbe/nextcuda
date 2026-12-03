#!/usr/bin/env bash
# Run GPU work the front door does not manage (a test, a benchmark, a build) under the GPU run lock (NS_GPU_LOCK,
# glue/serve/src/gpulock.rs): while it runs no model loads on the cards it names - requests are refused 503
# cards_taken (retryable), jobs wait, the video queue pauses; what is loaded keeps answering.
#
#   tooling/gpu-run.sh [--gpus 0,1] [--wait SECONDS] -- COMMAND ...
#
# --gpus: only those cards (each card's own lock, /tmp/ds2run.gpuN.lock: runs on different cards go side by side);
# none: the box's lock, every card. --wait: how long to wait for the lock (default 3600 s; 0 fails at once).
set -euo pipefail
lock="${NS_GPU_LOCK:-/tmp/ds2run.lock}"
gpus="" wait=3600
while [ $# -gt 0 ]; do
  case "$1" in
    --gpus) gpus="$2"; shift 2 ;;
    --wait) wait="$2"; shift 2 ;;
    --) shift; break ;;
    *) break ;;
  esac
done
[ $# -gt 0 ] || { echo "usage: $0 [--gpus 0,1] [--wait S] -- COMMAND ..." >&2; exit 2; }
if [ "$lock" = off ]; then exec "$@"; fi
if [ -z "$gpus" ]; then
  exec flock -w "$wait" "$lock" "$@"
fi
# one lock a card, taken in order (no two runs wait on each other crosswise)
dir=$(dirname "$lock"); stem=$(basename "$lock" .lock)
cmd=("$@")
run() {
  local first="$1"; shift
  if [ -z "$first" ]; then "${cmd[@]}"; return; fi
  flock -w "$wait" "$dir/$stem.gpu$first.lock" bash -c "$(declare -p cmd); $(declare -f run); dir='$dir' stem='$stem' wait='$wait'; run $*" 
}
IFS=, read -ra cards <<<"$gpus"
mapfile -t cards < <(printf '%s\n' "${cards[@]}" | sort -n | uniq)
run "${cards[@]}"
