#!/bin/bash
#SBATCH --job-name=table-a-fast
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --chdir=/home/Qirong.Ho/timur.aisin/MCTS_icml
#SBATCH --output=/home/Qirong.Ho/timur.aisin/MCTS_icml/outputs/table-a-%j.log
#SBATCH --open-mode=append
set -euo pipefail
cd /home/Qirong.Ho/timur.aisin/MCTS_icml
export TABLE_A_PARALLEL=2
exec bash inference/table_a.sbatch "$@"
