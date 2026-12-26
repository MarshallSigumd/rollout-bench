#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export ROLLOUT_HOME="${ROLLOUT_HOME:-$HOME/.local/share/rollout-bench}"
py="$ROLLOUT_HOME/venv/bin/python"
if [[ ! -x "$py" ]]; then
    echo "Run bash scripts/setup.sh first." >&2
    exit 1
fi
export PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2 PYTHONDONTWRITEBYTECODE=1
if [[ $# -gt 0 ]]; then
    exec "$py" -m rollout_bench.execute4 "$@"
fi
run="results/round4-$(date -u +%Y%m%dT%H%M%SZ)"
"$py" -m rollout_bench.execute4 --out "$run"
"$py" -m rollout_bench.campaign4 "$run" --publish "$run-verified" --write
echo "Dashboard: $run-verified/index.html"
