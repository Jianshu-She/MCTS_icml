#!/bin/bash
#SBATCH --job-name=math-iid6-dapo-7b
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --chdir=/home/Qirong.Ho/timur.aisin/MCTS_icml
#SBATCH --output=/home/Qirong.Ho/timur.aisin/MCTS_icml/outputs/iid6-dapo-7b-%j.log
#SBATCH --open-mode=append
set -euo pipefail
cd /home/Qirong.Ho/timur.aisin/MCTS_icml
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export XDG_CACHE_HOME="$PWD/.venv/cache-${SLURM_JOB_ID:?Run with Slurm}"
model=models/DAPO-MATH-step200-cbs-sweep-512-64
out="outputs/iid6-dapo-7b-$SLURM_JOB_ID"
echo "IID6 on MATH500 with $model"
echo "Results: $PWD/$out"
# Provisional 7B DAPO baseline. Match Tree6 job 24290 on all sampling controls.
resume=()
if [[ -n ${RESUME_FROM:-} ]]; then resume=(--resume-from "$RESUME_FROM"); fi
python -u inference/latency.py "${resume[@]}" --model "$model" --out "$out" --procedures iid6 \
    --data datasets/eval/minimal_math500.jsonl --seed 20250906 \
    --temperature 1.2 --top-p 0.95 --min-p 0.05 --cap 2048
python inference/latency_report.py "$out" | tee "$out/iid6.md"
