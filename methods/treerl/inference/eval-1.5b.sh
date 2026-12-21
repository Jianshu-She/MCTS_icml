#!/usr/bin/env bash
# Evaluate every saved checkpoint of one training run with both deployment procedures.
#   inference/eval-1.5b.sh <tree|chain> <run_dir> [data.jsonl] [result_subdir]
# For each <run_dir>/ckpt/_actor_global_step<N> it writes
#   <run_dir>/<result_subdir>/<method>/step_<N>/{summary.json,predictions.jsonl}.
# GPUS (default 0,1,2,3) lists the GPUs to use, one checkpoint per GPU at a time.
set -euo pipefail

METHOD=$1
RUN=$2
DATA=${3:-datasets/eval/minimal_math500.jsonl}
SUB=${4:-eval}

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

case $RUN in
  /*) ;;
  *) RUN=$ROOT/$RUN ;;
esac

export PYTHONPATH=$ROOT${PYTHONPATH:+:$PYTHONPATH}
export VLLM_USE_V1=0 TOKENIZERS_PARALLELISM=false
IFS=, read -ra G <<<"${GPUS:-0,1,2,3}"

mkdir -p "$RUN/$SUB"
i=0
pids=()
for CK in "$RUN"/ckpt/_actor_global_step*; do
  [ -f "$CK/model.safetensors" ] || continue
  STEP=${CK##*_actor_global_step}
  [ -f "$RUN/$SUB/$METHOD/step_$(printf %03d "$STEP")/summary.json" ] && continue

  CUDA_VISIBLE_DEVICES=${G[$i]} python -u inference/evaluate_checkpoint.py \
    --model "$CK" \
    --method "$METHOD" \
    --step "$STEP" \
    --data "$DATA" \
    --output-dir "$RUN/$SUB" \
    >"$RUN/$SUB/step$STEP.log" 2>&1 &

  pids+=($!)
  i=$((i + 1))

  # Every GPU is busy: wait for this round before starting the next.
  if [ $i = ${#G[@]} ]; then
    wait "${pids[@]}" || true
    i=0
    pids=()
  fi
done

[ ${#pids[@]} -gt 0 ] && wait "${pids[@]}" || true
