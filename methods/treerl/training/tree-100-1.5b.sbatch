#!/bin/bash
#SBATCH --job-name=tree-1.5b-100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --no-requeue
# Submit from a fixed repo root with the TreeRL environment on PATH.
# sbatch methods/treerl/training/tree-100-1.5b.sbatch [seed]
set -euo pipefail
source scripts/load-env.sh
seed=${1:-45}
out=${OUTPUT_ROOT:-$PWD/methods/treerl/outputs}/treerl/seed${seed}_tree_a100_${SLURM_JOB_ID}
mkdir -p "$(dirname "$out")"
mkdir "$out"
echo "$(date -Is) $(hostname) training in $out"
export GPUS=${CUDA_VISIBLE_DEVICES:-0,1,2,3} LAYOUT=4gpu UPDATES=100 SAVE_STEPS=50
export SAVE_BRANCH_TRACES=1
IFS=, read -ra visible <<<"$GPUS"
[[ ${#visible[@]} == 4 ]] || {
  echo "Expected four visible GPUs, got $GPUS" >&2; exit 1
}
export TREERL_CHECKPOINT_HOOK=$PWD/methods/treerl/training/submit-eval-1.5b.sh
methods/treerl/training/train-1.5b.sh tree "$seed" "$out"
# Retry missing submissions after training, without resubmitting successful ones.
for step in 50 100; do
  "$TREERL_CHECKPOINT_HOOK" "$out/ckpt/_actor_global_step$step" "$step"
done
