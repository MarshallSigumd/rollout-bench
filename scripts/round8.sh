#!/usr/bin/env bash
# Offline verification only. No launch or restoration of a service.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
exec python3 -B -m rollout_bench.reproduce8 "$@"
