#!/bin/bash
# Called synchronously by rank zero after the checkpoint is saved.
set -euo pipefail
ck=${1:?absolute checkpoint directory required}
step=${2:?step required}
[[ $ck == /*/ckpt/_actor_global_step"$step" && $step =~ ^(50|100)$ ]] || exit 2
out=${ck%/ckpt/*}
[[ -s $out/eval-$step.job ]] && exit 0
[[ -s $ck/checkpoint_complete.json && -s $ck/model.safetensors ]] || exit 1
cd "$(dirname "$0")/../../.."
# Keep the training worker's distributed and GPU environment out of the evaluation.
job=$(sbatch --parsable --partition="$SLURM_JOB_PARTITION" --chdir="$PWD" \
  --export=PATH,HOME,USER,CUDA_HOME,HF_HOME,HF_CLI,MCTS_ENV_FILE,HF_BUCKET,PYTHONDONTWRITEBYTECODE \
  --job-name="tree-eval-$step" --output="$out/eval-$step-%j.log" \
  methods/treerl/inference/eval-step-1.5b.sbatch "$out" "$step")
[[ -n $job ]]
echo "$job" >"$out/eval-$step.job"
echo "$(date -Is) submitted evaluation of step $step as $job"
