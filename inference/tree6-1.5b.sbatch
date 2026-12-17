#!/bin/bash
#SBATCH --job-name=math-tree6-1.5b
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --chdir=/home/Qirong.Ho/timur.aisin/MCTS_icml
#SBATCH --output=/home/Qirong.Ho/timur.aisin/MCTS_icml/outputs/tree6-1.5b-%j.log
#SBATCH --open-mode=append
set -euo pipefail
cd /home/Qirong.Ho/timur.aisin/MCTS_icml
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export XDG_CACHE_HOME="$PWD/.venv/cache-${SLURM_JOB_ID:?Run with Slurm}"
model=models/tree-vs-chain-qwen2.5-math-1.5b/seed45/tree_step50
out="outputs/tree6-1.5b-$SLURM_JOB_ID"
echo "Tree6 on MATH500 with $model"
echo "Results: $PWD/$out"
# Two roots, one fork per root and two new branches per fork.
python -u inference/latency.py --model "$model" --out "$out" --procedures tree6 \
    --data datasets/eval/minimal_math500.jsonl --tree6 2 1 2 --seed 20250906 \
    --temperature 1.2 --top-p 0.95 --min-p 0.0 --cap 1024
python inference/latency_report.py "$out" | tee "$out/tree6.md"
