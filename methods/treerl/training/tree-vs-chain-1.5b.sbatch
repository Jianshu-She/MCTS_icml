#!/bin/bash
#SBATCH --job-name=tree-vs-chain-1.5b
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=96
#SBATCH --mem=600G
#SBATCH --time=24:00:00
# One seed of the 1.5B tree-vs-chain comparison (Qwen2.5-Math-1.5B-Instruct, training/train-1.5b.sh defaults) end
# to end on an 8-GPU node: train the tree arm, evaluate it, train the chain arm, evaluate it.
#   sbatch training/tree-vs-chain-1.5b.sbatch <seed>        (submit from methods/treerl)
# UPDATES (default 50) is passed on to train-1.5b.sh; an arm whose last checkpoint already exists is not retrained.
# Reads <repo>/.env like train-1.5b.sh: outputs in $OUTPUT_ROOT/treerl, and with HF_BUCKET set the run folder,
# evaluation included, is mirrored to $HF_BUCKET/treerl.
set -u

SEED=$1
UPDATES=${UPDATES:-50}
export UPDATES
ROOT=${SLURM_SUBMIT_DIR:-$PWD}
cd "$ROOT" || exit 1
# shellcheck source=../../../scripts/load-env.sh
source "$ROOT/../../scripts/load-env.sh"
if [ -n "${OUTPUT_ROOT:-}" ]; then
  OUTDIR=$OUTPUT_ROOT/treerl
else
  OUTDIR=outputs
fi

for METHOD in tree chain; do
  OUT=$OUTDIR/seed${SEED}_${METHOD}
  # Train unless the final checkpoint already exists.
  if [ ! -f "$OUT/ckpt/_actor_global_step$UPDATES/model.safetensors" ]; then
    rm -rf "$OUT/ckpt" "$OUT/final"
    uv run --locked training/train-1.5b.sh "$METHOD" "$SEED" "$OUT"
  fi
  GPUS=0,1,2,3,4,5,6,7 uv run --locked inference/eval-1.5b.sh "$METHOD" "$OUT"
  if [ -n "${HF_BUCKET:-}" ]; then
    training/sync_outputs.sh "$OUT" "${HF_BUCKET%/}/treerl/$(basename "$OUT")"
  fi
done
