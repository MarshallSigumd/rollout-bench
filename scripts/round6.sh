#!/usr/bin/env bash
# Keep every reproduction separate from the published experiment.
set -euo pipefail
cd "$(dirname "$0")/.."
export ROLLOUT_HOME="${ROLLOUT_HOME:-$HOME/.local/share/rollout-bench}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2 PYTHONUTF8=1
py="$ROLLOUT_HOME/venv/bin/python"
root="results/round6-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p results
mkdir "$root"
echo "$root"
"$py" -m rollout_bench.engine6 "$root/cal-qwen" qwen
"$py" -m rollout_bench.engine6 "$root/cal-3b" qwen3b
"$py" -m rollout_bench.study6 freeze configs/round6_pilot.json "$root/pilot"
"$py" -m rollout_bench.study6 run "$root/pilot"
"$py" -m rollout_bench.study6 freeze configs/round6_campaign.json "$root/formal"
"$py" -m rollout_bench.study6 run "$root/formal"
"$py" -m rollout_bench.protection6 "$root/protection" --freeze configs/round6_protection.json
"$py" -m rollout_bench.protection6 "$root/protection"
"$py" -m rollout_bench.archive6 --publish "$root" --out "$root/report" --decode
"$py" -m rollout_bench.supplement6 --freeze configs/round6_supplement.json "$root/supplement"
"$py" -m rollout_bench.supplement6 run "$root/supplement"
"$py" -m rollout_bench.supplement6 --publish "$root/supplement" --out "$root/report-supplement" --decode
"$py" -m rollout_bench.pricecheck6 --observed-only --supplement "$root/report-supplement" --out "$root/report-prices"
