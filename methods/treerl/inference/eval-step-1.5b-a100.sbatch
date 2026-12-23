#!/bin/bash
#SBATCH --job-name=treerl-1.5b-eval
#SBATCH --account=faculty
#SBATCH --partition=long
#SBATCH --qos=gpu-12
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
# Submit from the repository root, with the training output directory and step.
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
source scripts/load-env.sh
if [[ -z ${CUDA_HOME:-} || $CUDA_HOME == /apps/local/nvidia/cuda-12.0 ]]; then
  export CUDA_HOME=/apps/local/spack/spack/linux-ubuntu22.04-x86_64/gcc-11.4.0/cuda-12.4.0-6x2avgbzs2ixmr46dmegunvedxgckdue
fi
if [[ ! -x "$CUDA_HOME/bin/nvcc" ]]; then
  echo "CUDA toolkit missing at $CUDA_HOME" >&2
  exit 1
fi
export PATH="$CUDA_HOME/bin:$PATH"
export HF_HOME=${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_BUCKET=''

exec uv run --project methods/treerl --locked --no-sync --offline \
  bash methods/treerl/inference/eval-step-1.5b.sbatch "$@"
