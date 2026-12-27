#!/usr/bin/env bash
# Each invocation owns a new tree. Use an absolute venv to keep imports isolated.
set -euo pipefail
cd "$(dirname "$0")/.."
export ROLLOUT_HOME="${ROLLOUT_HOME:-$HOME/.local/share/rollout-bench}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2 PYTHONUTF8=1
py="$ROLLOUT_HOME/venv/bin/python"
root="results/round5-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p results
mkdir "$root"
echo "$root"
"$py" -m rollout_bench.study5 freeze configs/round5_campaign.json "$root/frozen"
for job in pool511 apc-off qwen-edge qwen-main large-main qwen-ablate large-ablate qwen-feedback holdout pool128 pool212 smol; do
    "$py" -m rollout_bench.study5 run "$root/frozen" "$root" "$job" 2>&1 | tee "$root/$job.log"
done
"$py" -m rollout_bench.audit5 "$root" --decode --output "$root/windows.csv"
