#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export ROLLOUT_HOME="${ROLLOUT_HOME:-$HOME/.local/share/rollout-bench}"
python_bin="$ROLLOUT_HOME/venv/bin/python"
if [[ ! -x "$python_bin" ]]; then
  echo "Run bash scripts/setup.sh first." >&2
  exit 1
fi
export PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2 PYTHONDONTWRITEBYTECODE=1
exec "$python_bin" -m rollout_bench.campaign3 "$@"
