#!/bin/bash
#SBATCH --job-name=math-batch
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/a100-batch-%j.log
set -euo pipefail
out=${1:?Provide the snapshot folder}
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export XDG_CACHE_HOME="$PWD/.venv/cache-${SLURM_JOB_ID:?}"
for method in tree6 iid6; do
    for size in 1 2 4 8; do
        .venv/bin/python -u "$out/profile_batch.py" "$out" "$method" "$size"
        if [[ ${2:-} == single ]]; then exit 0; fi
    done
done
