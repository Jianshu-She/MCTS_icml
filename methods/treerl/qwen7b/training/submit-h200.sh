#!/usr/bin/env bash
# Run from a dedicated checkout. This only uses Git, Slurm and small file checks.
set -euo pipefail

profile=${1:-}
mode=${2:-smoke}
case "$profile" in
  m7i | r1) size=7b ;;
  q14) size=14b ;;
  *) echo "Choose q14, r1 or m7i" >&2; exit 2 ;;
esac
steps=${3:-100}
seed=${4:-45}
job=methods/treerl/qwen7b/training/h200.sbatch
case $steps in
  100) wall=3-00:00:00 ;;
  340) wall=7-00:00:00 ;;
  *) echo "Choose 100 (draft) or 340 (TreeRL Figure 6)" >&2; exit 2 ;;
esac
mem=256G
if [[ $profile == q14 ]]; then
  wall=08:00:00
  mem=512G
fi
[[ $seed =~ ^(0|[1-9][0-9]{0,9})$ && $seed -le 4294967294 ]] || { echo "Invalid seed" >&2; exit 2; }
if [[ $mode == pilot ]]; then
  [[ $steps == 100 && $# -le 6 ]] || { echo "Pilot uses the 100-update schedule" >&2; exit 2; }
  rate=${5:?Enter the all-in credits per hour for the entire four-H200 job}
  minutes=$(python3 methods/treerl/qwen7b/training/pilot.py limit "$rate")
  echo "Timing only: $profile, seed $seed, 3 updates, one checkpoint, no follow-up jobs"
  if [[ $# == 5 ]]; then
    echo "Preview only. Append --submit to queue this pilot."
    exit 0
  fi
  [[ $6 == --submit ]] || exit 2
fi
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
prefix=tree$size-$profile-8k-$steps-seed$seed
name=t$size-$profile-$steps-$seed-${commit:0:8}
if [[ $mode == pilot ]]; then name=timing-$profile-$seed-${commit:0:8}; fi
if [[ $mode == eval ]]; then
  train=${5:?Pass the completed full training job ID}
  [[ $train =~ ^[0-9]+$ ]] || exit 2
  name=t$size-eval-$train
fi
queued=$(squeue --noheader --me --name="$name,$name-test" --format=%i)
[[ -z $queued ]] || { echo "Already queued or running: $queued" >&2; exit 1; }
submit() {
  local id
  id=$(sbatch --parsable "$@") || return 1
  id=${id%%;*}
  [[ $id =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch response: $id" >&2; return 1; }
  echo "$id"
}

options=(--job-name="$name" --time="$wall" --mem="$mem" --no-requeue)
case $mode in
  pilot)
    id=$(submit --job-name="$name" --time="$minutes" --mem="$mem" --no-requeue "$job" "$profile" pilot "$steps" "$seed" "$commit" "$rate" "$minutes")
    echo "Timing job $id"
    echo "Report: $OUTPUT_ROOT/treerl/$prefix-pilot-$id/timing.json"
    exit 0
    ;;
  eval)
    out=$OUTPUT_ROOT/treerl/$prefix-full-$train
    [[ -s $out/success && $(cat "$out/success") == "$commit" ]] || {
      echo "Need a completed training run with the same profile, schedule, seed and commit" >&2
      exit 1
    }
    job=methods/treerl/qwen7b/eval/h200.sbatch
    args=("$profile" "$steps" "$seed" "$train" "$commit")
    for ((step=20; step<=steps; step+=20)); do
      [[ -s $out/ckpt/_actor_global_step$step/checkpoint_complete.json ]] || {
        echo "Missing checkpoint at step $step" >&2
        exit 1
      }
    done
    smoke=$(submit --job-name="$name-test" --time=01:00:00 "$job" "${args[@]}" smoke)
    echo "Evaluation smoke job $smoke"
    array=$(submit --job-name="$name" --dependency="afterok:$smoke" --kill-on-invalid-dep=yes \
      --array="20-$steps:20%1" "$job" "${args[@]}" "$smoke")
    echo "Evaluation array $array"
    exit 0
    ;;
  smoke | pair)
    if [[ $profile == q14 && $mode == pair ]]; then
      # One allocation for both phases, so even a cold start counts toward the eight hours.
      [[ $# -le 4 ]] || { echo "Usage: $0 q14 pair [100|340] [seed]" >&2; exit 2; }
      full=$(submit "${options[@]}" "$job" "$profile" pair "$steps" "$seed" "$commit")
      echo "Training job $full (includes smoke test, $wall total)"
      echo "Training output: $OUTPUT_ROOT/treerl/$prefix-full-$full"
      exit 0
    fi
    smoke=$(submit --job-name="$name-test" --time=03:00:00 --mem="$mem" "$job" "$profile" smoke "$steps" "$seed" "$commit")
    echo "Smoke job $smoke"
    [[ $mode == pair ]] || exit 0
    options+=(--dependency="afterok:$smoke" --kill-on-invalid-dep=yes)
    ;;
  full)
    smoke=${5:?Pass the successful smoke job ID}
    [[ $smoke =~ ^[0-9]+$ ]] || exit 2
    prior=${OUTPUT_ROOT:?}/treerl/$prefix-smoke-$smoke
    [[ -s $prior/smoke-eval.json && $(cat "$prior/success") == "$commit" ]] || {
      echo "Need a successful smoke for this checkout, schedule and seed" >&2
      exit 1
    }
    ;;
  *) echo "Usage: $0 {r1|m7i|q14} {smoke|pair|full|eval|pilot} [100|340] [seed] [prior-job-id or pilot-rate [--submit]]" >&2; exit 2 ;;
esac
full=$(submit "${options[@]}" "$job" "$profile" full "$steps" "$seed" "$commit" "$smoke")
echo "Training job $full"
