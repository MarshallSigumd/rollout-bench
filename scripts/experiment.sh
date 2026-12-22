#!/usr/bin/env bash
# Complete paired GPU experiment. Run the two models sequentially on one GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
export ROLLOUT_HOME="${ROLLOUT_HOME:-$HOME/.local/share/rollout-bench}"
python_bin="$ROLLOUT_HOME/venv/bin/python"
if [[ ! -x "$python_bin" ]]; then
  echo "Run bash scripts/setup.sh first." >&2
  exit 1
fi
repeats="${1:-4}"
if [[ ! "$repeats" =~ ^[1-9][0-9]*$ ]]; then
  echo "Expected a positive repetition count." >&2
  exit 1
fi
mkdir -p results
out=$(mktemp -d "results/paired-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
runs=()
for model in qwen smol; do
  bash scripts/run.sh --suite comparison --model "$model" --apc on --strategy both \
    --repeat "$repeats" --warmup 4 --out "$out/$model"
  found=("$out/$model"/*)
  "$python_bin" -m rollout_bench.check "${found[0]}"
  runs+=("${found[0]}")
done
"$python_bin" -m rollout_bench.compare "${runs[@]}" --out "$out"
echo "Comparison: $out/index.html"
