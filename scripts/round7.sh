#!/usr/bin/env bash
# Default: CPU validation of this publication. A new measurement is always isolated.
set -euo pipefail
cd "$(dirname "$0")/.."
base=$PWD
export ROLLOUT_HOME="${ROLLOUT_HOME:-$HOME/.local/share/rollout-bench}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2 PYTHONUTF8=1 TOKENIZERS_PARALLELISM=false
if [[ "${1:-}" != "--measure-development" && "${1:-}" != "--prepare-only" ]]; then
  exec python3 -B -m rollout_bench.reproduce7 "$@"
fi
py="$ROLLOUT_HOME/venv/bin/python"
test -x "$py"
mkdir -p results
trial=$(mktemp -d "$base/results/r7-XXXXXXXX")
echo "New independent experiment at $trial"
mkdir "$trial/experiments" "$trial/results"
cp -R rollout_bench configs "$trial/"
mkdir "$trial/experiments/round7"
cp -R experiments/round7/frozen "$trial/experiments/round7/"
ln -s "$base/data" "$trial/data"
for folder in round5 round6-supplement; do
  ln -s "$base/experiments/$folder" "$trial/experiments/$folder"
done
cd "$trial"
"$py" -B -m rollout_bench.offline7
"$py" -B -m rollout_bench.campaign7 freeze_aux
"$py" -B - <<'PY'
from rollout_bench.study7 import DEST, ROOT, engine6, engine_files, require, sha, verify, write
p = verify()
require(engine_files()==p["engine"],"vLLM source mismatch")
for model in p["models"].values():
    root = engine6.HOME/"models"/model["name"]
    require(all(sha(root/k)==v for k,v in model["files"].items()),"model mismatch")
write(DEST/"gates"/"selection-lock.json",dict(utc=engine6.utc(),
      selection=sha(ROOT/"rollout_bench/selection7.py"),config=p["config"],locked_before="base-00"))
PY
if [[ "$1" == "--prepare-only" ]]; then
  echo "Verified inputs and replayed offline decisions. No inference launched."
  exit 0
fi
"$py" -B -m rollout_bench.study7 cal
"$py" -B -m rollout_bench.campaign7 base early
"$py" -B -m rollout_bench.selection7
"$py" -B -m rollout_bench.audit7 cal base early
"$py" -B -m rollout_bench.recheck7 base early
"$py" -B -m rollout_bench.comparisons7 base early
"$py" -B -m rollout_bench.dashboard7
echo "Complete. More diagnostics may be run explicitly in the new directory."
