#!/usr/bin/env bash
# Both sections are outside the formal comparisons. Run separately if needed.
set -euo pipefail
cd "$(dirname "$0")/.."
py="${ROLLOUT_HOME:-$HOME/.local/share/rollout-bench}/venv/bin/python"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2
root="results/round5-cal-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$root"
for item in a-stock a-end a-block b-end b-block b-stock; do
    "$py" -m rollout_bench.study4 "$root/$item" calibration four grouped --probe "${item#*-}" --repeats 2
done
"$py" -m rollout_bench.study5 freeze configs/round5_live.json "$root/live/frozen"
"$py" -m rollout_bench.study5 run "$root/live/frozen" "$root/live" a-live b-live
