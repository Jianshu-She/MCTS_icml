#!/bin/bash
#SBATCH --job-name=math-iid6
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --chdir=/home/Qirong.Ho/timur.aisin/MCTS_icml
#SBATCH --output=/home/Qirong.Ho/timur.aisin/MCTS_icml/outputs/iid6-%j.log
#SBATCH --open-mode=append
set -euo pipefail
cd /home/Qirong.Ho/timur.aisin/MCTS_icml
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export XDG_CACHE_HOME="$PWD/.venv/cache-${SLURM_JOB_ID:?Run with Slurm}"
model=models/tree-vs-chain-qwen2.5-math-1.5b/seed45/chain_step50
out="outputs/iid6-$SLURM_JOB_ID"
echo "IID6 on MATH500 with 1.5B chain REINFORCE, seed 45 step 50"
echo "Results: $PWD/$out"
python -u inference/latency.py --model "$model" --out "$out" --procedures iid6 \
    --data datasets/eval/minimal_math500.jsonl --cap 1024 --seed 20250906
python inference/latency_report.py "$out" | tee "$out/iid6.md"
