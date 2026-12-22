#!/usr/bin/env bash
# Rebuild the isolated WSL/Linux environment. Run with bash from any directory.
set -euo pipefail
cd "$(dirname "$0")/.."
home="${ROLLOUT_HOME:-$HOME/.local/share/rollout-bench}"
envdir="$home/venv"
python3.12 -m venv "$envdir"
"$envdir/bin/python" -m pip install --disable-pip-version-check uv==0.10.9
export UV_HTTP_TIMEOUT=240 UV_HTTP_RETRIES=4 UV_CONCURRENT_DOWNLOADS=5
"$envdir/bin/uv" pip install --python "$envdir/bin/python" -r requirements.lock
"$envdir/bin/uv" pip check --python "$envdir/bin/python"
fetch_model() (
  repo="$1"
  revision="$2"
  manifest="$PWD/scripts/$3"
  model_dir="$home/models/${repo##*/}"
  mkdir -p "$model_dir"
  cd "$model_dir"
  while read -r checksum file; do
    if echo "$checksum  $file" | sha256sum --status -c - 2>/dev/null; then
      continue
    fi
    echo "Downloading $repo/$file"
    url="${HF_ENDPOINT:-https://huggingface.co}/$repo/resolve/$revision/$file"
    curl -fSL --retry 4 --connect-timeout 20 --speed-time 90 --speed-limit 64 \
      --continue-at - -o "$file.part" "$url"
    echo "$checksum  $file.part" | sha256sum -c -
    mv -- "$file.part" "$file"
  done < "$manifest"
  sha256sum -c "$manifest"
)
fetch_model Qwen/Qwen2.5-0.5B-Instruct 7ae557604adf67be50417f59c2c2f167def9a775 model.sha256
fetch_model HuggingFaceTB/SmolLM2-135M-Instruct 12fd25f77366fa6b3b4b768ec3050bf629380bac smol.sha256
"$envdir/bin/python" -c 'import torch, vllm; print("vLLM", vllm.__version__, "torch", torch.__version__, "GPU", torch.cuda.get_device_name(0))'
