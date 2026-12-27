#!/usr/bin/env bash
# Add the pinned model to the existing WSL/Linux environment.
set -euo pipefail
manifest="$(cd "$(dirname "$0")" && pwd)/qwen3b.sha256"
model=Qwen2.5-3B-Instruct-AWQ
rev=3559b226e8ce77211e2c1bd7ddfb7686fec4d6dd
path="${ROLLOUT_HOME:-$HOME/.local/share/rollout-bench}/models/$model"
mkdir -p "$path"
cd "$path"
while read -r hash file; do
  if [[ -e "$file" ]]; then
    echo "$hash  $file" | sha256sum -c -
    continue
  fi
  curl -fsSL --connect-timeout 20 --speed-time 90 --speed-limit 256 --retry 4 -C - \
    "https://huggingface.co/Qwen/$model/resolve/$rev/$file?download=true" -o "$file.part"
  echo "$hash  $file.part" | sha256sum -c -
  mv -n -- "$file.part" "$file"
done < "$manifest"
sha256sum -c "$manifest"
