#!/usr/bin/env bash
# Evaluate one 7B checkpoint on one question set, one GPU: greedy (flat deployment) and Tree30 = EPTree M6/N2/L1/T2,
# 30 paths, majority vote (tree deployment), with the training run's sampler.
#   qwen7b/eval/eval-7b.sh <m7i|m7p|lr5> <model_dir> <math500|heldout500|ext> <run_dir> <tree|chain> <step>
# Writes <run_dir>/<eval|eval_confirm|eval_ext>/<method>/step_<SSS>/{summary.json,predictions.jsonl}; that layout
# is what analysis/screen.py and analysis/convince.py read. Base model: method chain, step 0, run_dir <root>/base.
# GPU: CUDA_VISIBLE_DEVICES (default 0).
set -euo pipefail

VARIANT=$1
MODEL=$2
SET=$3
RUN=$4
METHOD=$5
STEP=$6
Q=$(cd "$(dirname "$0")/.." && pwd)

case $VARIANT in
  m7i) MINP=0.05 ;;
  m7p | lr5) MINP=0.0 ;;
  *)
    echo "variant must be m7i, m7p or lr5" >&2
    exit 2
    ;;
esac

case $SET in
  math500)
    DATA=$Q/data/math500.jsonl
    # shellcheck disable=SC2209 # the folder name "eval", not the builtin
    SUB=eval
    ;;
  heldout500)
    DATA=$Q/data/math_heldout500.jsonl
    SUB=eval_confirm
    ;;
  ext)
    DATA=$Q/data/math_heldout_ext.jsonl
    SUB=eval_ext
    ;;
  *)
    echo "set must be math500, heldout500 or ext" >&2
    exit 2
    ;;
esac

export VLLM_USE_V1=0 CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
ARGS=(
  --model "$MODEL"
  --method "$METHOD"
  --step "$STEP"
  --data "$DATA"
  --output-dir "$RUN/$SUB"
  --prompt-max-len 1024
  --node-max-tokens 2048
  # The training run's sampler
  --tree-temperature 1.2
  --top-p 0.95
  --min-p "$MINP"
  # Tree30: EPTree M6/N2/L1/T2
  --m 6
  --n 2
  --l 1
  --t 2
  --seed 20250906
  --gpu-memory-utilization 0.85
  --skip-shadow-charge
)
python3 -u "$Q/eval/evaluate_m7.py" "${ARGS[@]}"
