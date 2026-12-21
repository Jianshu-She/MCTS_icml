# shellcheck shell=bash
# Shared by the two verl forks. Callers set ROOT to their absolute method directory.
# Load settings before reading any method-specific variables. Shell overrides win.
source "${ROOT:?set ROOT to the method directory}/../../scripts/load-env.sh"

method_init() {
  local method=${1:?method required} run=${2:?run name required}
  if [[ $method != "${ROOT##*/}" || ! $run =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$ ]]; then
    echo "Invalid method or run name: $method/$run" >&2
    return 2
  fi
  cd "$ROOT" || return 1
  local base=$ROOT/outputs
  if [[ -n ${OUTPUT_ROOT:-} ]]; then
    base=$OUTPUT_ROOT/$method
  fi
  RUN_DIR=$(realpath -m "${RUN_DIR:-$base/$run}") || return 1
  export RUN_DIR
  # Each method must import its own copy of verl, including in Ray workers.
  export PYTHONPATH=$ROOT${PYTHONPATH:+:$PYTHONPATH}
  if [[ -n ${WANDB_PROJECT:-} ]]; then
    local path_id
    path_id=$(printf %s "$RUN_DIR" | cksum | cut -d' ' -f1)
    export WANDB_RUN_ID=${WANDB_RUN_ID:-$method-$run-$path_id}
    export WANDB_RESUME=${WANDB_RESUME:-allow}
  fi
  if [[ -n ${HF_BUCKET:-} && $HF_BUCKET != hf://buckets/*/* ]]; then
    echo "Expected HF_BUCKET=hf://buckets/<owner>/<bucket>" >&2
    return 2
  fi
  _method_destination=${HF_BUCKET:-}
  _method_destination=${_method_destination%/}/$method/$run
}

method_run() {
  local stage=${1:?stage required}
  shift
  if [[ ${DRY_RUN:-0} == 1 ]]; then
    printf 'Run directory: %s\n' "$RUN_DIR"
    printf '%q ' "$@"
    printf '\n'
    return 0
  fi
  mkdir -p "$RUN_DIR" || return 1
  # Preserve both command and log failures even if a caller disabled pipefail.
  (
    set -o pipefail
    "$@" 2>&1 | tee -a "$RUN_DIR/$stage.log"
  ) || return $?
  # Only mirror completed stages. These forks write sharded checkpoints without
  # TreeRL's checkpoint_complete.json, so its periodic watcher is unsuitable.
  if [[ -n ${HF_BUCKET:-} ]]; then
    local hf=${HF_CLI:-hf}
    if [[ -z ${HF_CLI:-} ]] && command -v uv >/dev/null && [[ -x $(uv tool dir --bin)/hf ]]; then
      hf=$(uv tool dir --bin)/hf
    fi
    "$hf" sync "$RUN_DIR" "$_method_destination" --format quiet
  fi
}
