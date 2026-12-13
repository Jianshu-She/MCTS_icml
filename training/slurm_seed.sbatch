#!/bin/bash
#SBATCH --job-name=tree-vs-chain
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=96
#SBATCH --mem=600G
#SBATCH --time=24:00:00
# One seed end to end on an 8-GPU node: train tree, evaluate, train chain, evaluate.
#   sbatch training/slurm_seed.sbatch <seed>        (submit from the repository root)
set -u
SEED=$1; ROOT=${SLURM_SUBMIT_DIR:-$PWD}; cd "$ROOT"
for METHOD in tree chain; do
  OUT=outputs/seed${SEED}_${METHOD}
  [ -f $OUT/ckpt/_actor_global_step50/model.safetensors ] || { rm -rf $OUT/ckpt $OUT/final; training/train.sh $METHOD $SEED $OUT; }
  GPUS=0,1,2,3,4,5,6,7 inference/eval_run.sh $METHOD $OUT
done
