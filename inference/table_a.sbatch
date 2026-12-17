#!/bin/bash
#SBATCH --job-name=table-a
#SBATCH --partition=h200
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --chdir=/home/Qirong.Ho/timur.aisin/MCTS_icml
#SBATCH --output=/home/Qirong.Ho/timur.aisin/MCTS_icml/outputs/table-a-%j.log
#SBATCH --open-mode=append
# Run from repo root. Supply the registered project with sbatch --comment=...
# No arguments uses the local 1.5B pair. Optional arguments: TREE_MODEL DAPO_MODEL [GREEDY_MODEL] or --smoke
set -euo pipefail
cd "/home/Qirong.Ho/timur.aisin/MCTS_icml"
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export XDG_CACHE_HOME="$PWD/.venv/cache-${SLURM_JOB_ID:?Run with sbatch}"
out="outputs/table-a-$SLURM_JOB_ID"
report="$out/table-a.md"
mode="MATH500 benchmark"
options=(--cap "${CAP:-8192}" --seed "${SEED:-20250906}")
if [[ $# == 0 ]]; then
    mode="MATH500, 1.5B TreeRL and chain REINFORCE, seed 45 step 50"
    tree=models/tree-vs-chain-qwen2.5-math-1.5b/seed45/tree_step50
    iid_model=models/tree-vs-chain-qwen2.5-math-1.5b/seed45/chain_step50
    greedy=$tree
    options=(--cap "${CAP:-1024}" --seed "${SEED:-20250906}")
elif [[ $# == 1 && $1 == --smoke ]]; then
    mode="Smoke test only, 1.5B TreeRL used for all procedures"
    tree=models/tree-vs-chain-qwen2.5-math-1.5b/seed44/tree_step40
    iid_model=$tree
    greedy=$tree
    options=(--limit 2 --cap 128 --calibration-size 2)
elif [[ $# == 2 || $# == 3 ]]; then
    tree=$1
    iid_model=$2
    greedy=${3:-$tree}
else
    echo "Usage: sbatch inference/table_a.sbatch TREE_MODEL DAPO_MODEL [GREEDY_MODEL] or --smoke" >&2
    exit 2
fi
for model in "$tree" "$iid_model" "$greedy"; do
    if [[ ! -f "$model/config.json" ]] || ! compgen -G "$model/*.safetensors" >/dev/null; then
        echo "Expected a local checkpoint with config.json and safetensors in $model" >&2
        exit 2
    fi
done
mkdir -p outputs
mkdir "$out"
echo "$mode"
echo "Report: $PWD/$report"
if [[ ${TABLE_A_PARALLEL:-1} == 2 ]]; then
    exec python -u inference/table_a_parallel.py "$out" "$mode" "$tree" "$iid_model" "${options[@]}"
fi
runs=()
threshold=${THRESHOLD:-}
for proc in greedy iid6 tree6 dynamic1 dynamic6 tree30; do
    model=$tree
    extra=()
    case $proc in
        greedy) model=$greedy ;;
        iid6) model=$iid_model ;;
        dynamic*) if [[ -n $threshold ]]; then extra=(--threshold "$threshold"); fi ;;
    esac
    echo "Running $proc with $model"
    python -u inference/latency.py --model "$model" --out "$out/$proc" \
        --procedures "$proc" "${options[@]}" "${extra[@]}"
    if [[ $proc == dynamic1 ]]; then
        threshold=$(python -c 'import json,sys; print(float(json.load(open(sys.argv[1]))["threshold"]))' "$out/$proc/config.json")
    fi
    runs+=("$out/$proc")
    # Keep the previous report readable if interrupted during the next procedure.
    {
        echo "# $mode"
        echo
        echo "Completed ${#runs[@]} of 6 procedures."
        echo
        python inference/latency_report.py --combined "${runs[@]}"
    } > "$report.tmp"
    mv "$report.tmp" "$report"
done
cat "$report"
