# shellcheck shell=bash
# The worker dispatches tree inference only on non-validation batches.
# Use this exact set of rollout options for training and standalone generation.
export VLLM_USE_V1=0 VLLM_ATTENTION_BACKEND=XFORMERS TORCH_NCCL_AVOID_RECORD_STREAMS=1
unset RAY_ADDRESS

tree_options() {
  local prefix=$1 width=$2 branches=${3:-2} segment=${4:-512} depth=${5:-14}
  # Read by both launchers after calling tree_options.
  # shellcheck disable=SC2034
  TREE_ARGS=(
    "+$prefix.infer_mode=tree"
    "+$prefix.tree_max_width=$width"
    "+$prefix.tree_fixed_step_div=$branches"
    "+$prefix.tree_max_token_per_step=$segment"
    "+$prefix.tree_max_depth=$depth"
    "+$prefix.tree_div_policy=fixed_avg"
    "+$prefix.tree_divergence_budget_control=by_fixed_div"
    "+$prefix.tree_total_budget_policy=by_response_traj"
    "+$prefix.tree_fallback_traj_policy=soft_boxed_and_eos"
    "+$prefix.tree_fallback_policy=random"
    "+$prefix.tree_boxed_eos_policy=boxed_and_eos_first"
    "+$prefix.tree_cal_entropy=True"
    "+$prefix.tree_n_logprob=0"
  )
}
