#!/usr/bin/env bash
# Secondary forward/reverse series for the four instrumentation paths.
set -euo pipefail
cd "$(dirname "$0")/.."
py="${ROLLOUT_HOME:-$HOME/.local/share/rollout-bench}/venv/bin/python"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2 PYTHONUTF8=1
root="${1:-results/round5-paired-$(date -u +%Y%m%dT%H%M%SZ)}"
mkdir -p results
mkdir "$root"
"$py" -m rollout_bench.study5 freeze configs/round5_live.json "$root/live/frozen"
for item in a-stock a-end a-block a-live b-live b-block b-end b-stock; do
    echo "$item $(date -u)" | tee -a "$root/order.log"
    case "$item" in
        *-live) "$py" -m rollout_bench.study5 run "$root/live/frozen" "$root/live" "$item" ;;
        *) "$py" -m rollout_bench.study4 "$root/base/$item" calibration four grouped --probe "${item#*-}" --repeats 2 ;;
    esac
done
