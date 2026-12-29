#!/usr/bin/env bash
# Run from a dedicated checkout. This only uses Git, Slurm and small file checks.
set -euo pipefail

profile=${1:-}
[[ $profile == m7i || $profile == r1 ]] || { echo "Choose r1 or m7i" >&2; exit 2; }
mode=${2:-smoke}
steps=${3:-100}
seed=${4:-45}
job=methods/treerl/qwen7b/training/h200.sbatch
case $steps in
  100) wall=3-00:00:00 ;;
  340) wall=7-00:00:00 ;;
  *) echo "Choose 100 (draft) or 340 (TreeRL Figure 6)" >&2; exit 2 ;;
esac
[[ $seed =~ ^(0|[1-9][0-9]{0,9})$ && $seed -le 4294967294 ]] || { echo "Invalid seed" >&2; exit 2; }
[[ -f $job && -f .env ]] || { echo "Run from the checkout root with .env" >&2; exit 2; }
unset MCTS_ENV_FILE OUTPUT_ROOT WANDB_ENTITY WANDB_PROJECT
source scripts/load-env.sh
: "${WANDB_PROJECT:?Set WANDB_PROJECT in .env}" "${OUTPUT_ROOT:?Set OUTPUT_ROOT in .env}"
[[ $OUTPUT_ROOT == /* && $OUTPUT_ROOT != "$PWD"* ]] || {
  echo "Use an absolute OUTPUT_ROOT outside the run worktree" >&2
  exit 1
}
changes=$(git status --porcelain -- methods/treerl scripts common)
[[ -z $changes ]] || { echo "Dirty checkout" >&2; exit 1; }
commit=$(git rev-parse HEAD)
name=t7b-$profile-$steps-$seed-${commit:0:8}
queued=$(squeue --noheader --me --name="$name,$name-test" --format=%i)
[[ -z $queued ]] || { echo "Already queued or running: $queued" >&2; exit 1; }
submit() {
  local id
  id=$(sbatch --parsable "$@") || return 1
  id=${id%%;*}
  [[ $id =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch response: $id" >&2; return 1; }
  echo "$id"
}

options=(--job-name="$name" --time="$wall")
case $mode in
  smoke | pair)
    smoke=$(submit --job-name="$name-test" "$job" "$profile" smoke "$steps" "$seed" "$commit")
    echo "Smoke job $smoke"
    [[ $mode == pair ]] || exit 0
    options+=(--dependency="afterok:$smoke" --kill-on-invalid-dep=yes)
    ;;
  full)
    smoke=${5:?Pass the successful smoke job ID}
    [[ $smoke =~ ^[0-9]+$ ]] || exit 2
    prior=${OUTPUT_ROOT:?}/treerl/tree7b-$profile-8k-$steps-seed$seed-smoke-$smoke
    [[ -s $prior/smoke-eval.json && $(cat "$prior/success") == "$commit" ]] || {
      echo "Need a successful smoke for this checkout, schedule and seed" >&2
      exit 1
    }
    ;;
  *) echo "Usage: $0 {r1|m7i} {smoke|pair|full} [100|340] [seed] [completed-smoke-id]" >&2; exit 2 ;;
esac
full=$(submit "${options[@]}" "$job" "$profile" full "$steps" "$seed" "$commit" "$smoke")
echo "Training job $full"
