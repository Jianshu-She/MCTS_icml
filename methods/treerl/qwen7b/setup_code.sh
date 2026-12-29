#!/usr/bin/env bash
# Build the 7B code tree: a copy of this repo's openrlhf/ + training/train_reinforce_ray.py + configs/ with
# qwen7b/patches/treerl_7b.patch applied (min-p, cap credit, actor/ref colocation, ZeRO group split, resume).
# Output: qwen7b/build/ (git-ignored). The 1.5B code at the repo root is not modified.
set -euo pipefail
Q=$(cd "$(dirname "$0")" && pwd)
ROOT=$(dirname "$Q")
if [[ $# == 0 ]]; then
  OUT=$Q/build
  rm -rf "$OUT"
else
  # Never replace another job's build.
  OUT=$1
  mkdir "$OUT"
fi
mkdir -p "$OUT/training"
cp -R "$ROOT/openrlhf" "$ROOT/configs" "$OUT/"
cp "$ROOT/training/train_reinforce_ray.py" "$OUT/training/"
patch -s -f -F0 -p1 -d "$OUT" <"$Q/patches/treerl_7b.patch"
cp "$OUT/training/train_reinforce_ray.py" "$OUT/train_reinforce_ray.py"
echo "7B code ready in $OUT"
