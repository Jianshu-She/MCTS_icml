---
status: in progress
parent:
depends-on: [layout-uv]
updated: 2026-12-23
---

# A100 handoff for TreeRL 1.5B

Reproduce [H200 job 25210](https://wandb.ai/timur-aisin-mbzuai/mcts-icml/runs/seed45_tree-3839171120)
on the other cluster. Start from Qwen2.5-Math-1.5B-Instruct, seed 45, and train the
tree arm for **100 updates**. Keep the two actor GPUs, one reference GPU and one
vLLM engine. Use the same 1,600 prompts, 16 prompts per update, 30 trajectories
per prompt, BF16 and vLLM V0. The H200 run took 5 h 11 min and used about 250 GB
for checkpoints, traces and the final export. A100 memory fit and runtime are unknown.

## Launch on the training account

Use [`tree-1.5b-a100.sbatch`](../../../../methods/treerl/training/tree-1.5b-a100.sbatch)
with `ta-dev` at `cfa8b2e` or a later checkout that includes the same training settings.
The existing TA login makes uv available on `PATH` and sets `XDG_CACHE_HOME`
to the account's TA cache. The launcher derives `HF_HOME` from that location
and selects CIAI's verified Spack CUDA 12.4 toolkit when `CUDA_HOME` is unset
or points to the TA login's CUDA 12.0 default. The locked environment uses
Python 3.12, PyTorch 2.6.0+cu124, DeepSpeed 0.16.7, Ray 2.47.1 and vLLM 0.8.5.
For a fresh environment or missing model, prepare them on a node with network
access. From a TA login at the repository root:

```bash
uv sync --project methods/treerl --locked
HF_HUB_OFFLINE=0 uv run --project methods/treerl --locked python -c \
  'from huggingface_hub import snapshot_download; print(snapshot_download("Qwen/Qwen2.5-Math-1.5B-Instruct", revision="aafeb0fc6f22cbf0eaeed126eff8be45b0360a35"))'
```

The launcher resolves the cached model at that revision. If the pinned model is
already staged elsewhere, set `BASE_MODEL` to its absolute directory and skip
the download. Allow at least the approximately 250 GB used by the H200 run,
plus space for the model, environment, caches and logs.

For W&B, authenticate as the training account and set the destination project.
The launcher sets the model-method-GPU group and training run name consistently
with the [W&B rules](../knowledge/results.md#wb-checkpoint-logging).

```bash
uv run --project methods/treerl --locked wandb login
export WANDB_PROJECT=mcts-icml
export WANDB_ENTITY=YOUR_WANDB_ENTITY
```

W&B logging is optional and is enabled when `WANDB_PROJECT` is set. The
launcher loads the repository's `.env` by default and accepts an explicit
account-specific settings file via `MCTS_ENV_FILE`. Exported variables take
precedence.

Submit from the repository root. The target account uses CIAI's `faculty`
Slurm account, `long` partition and `gpu-12` QoS (72-hour limit and 12 GPUs
per user). The launcher requests one node, four A100s, 48 CPUs, 220 GB RAM
and 24 hours. CIAI GPU nodes have 256 GB of host RAM. Resource requests can
be overridden with `sbatch` options.

```bash
sbatch methods/treerl/training/tree-1.5b-a100.sbatch 45
```

## Next steps

Monitor CIAI job 517173 until it completes.
The launcher verifies four matching full A100s, builds FusedAdam before starting
Ray, and runs the existing TreeRL training script for 100 updates. Check its
output directory at `$OUTPUT_ROOT/treerl/seed45_tree_a100_<job-id>` for ten model
and optimizer checkpoint pairs, the final export, 800 trace records per actor,
`training.log` and `provenance/`. Keep optimizer state local. When comparing
checkpoints, save the inference layout as `TreeRL-A100`.
For the timing comparison, the earlier layout record specified H200 updates
2 and 3, which took 190.27 and 185.17 seconds from successive W&B
`train/global_step` timestamps. Compare the corresponding A100 updates.

Queue one MATH500 greedy and Tree30 evaluation on a single A100 for each of
updates 20, 50, 70 and 100, after the training job succeeds. Submit from the
training account and the repository root:

```bash
source scripts/load-env.sh
out="$OUTPUT_ROOT/treerl/seed45_tree_a100_517173"
for step in 20 50 70 100; do
  [[ -s "$out/eval-$step.job" ]] && continue
  job=$(sbatch --parsable --dependency=afterok:517173 --kill-on-invalid-dep=yes \
    --job-name="tree-eval-$step" --output="$out/eval-$step-%j.log" \
    methods/treerl/inference/eval-step-1.5b-a100.sbatch "$out" "$step") || break
  printf '%s\n' "$job" | tee "$out/eval-$step.job"
done
```

## History

2026-12-23 — Committed the local A100 checkpoint-hook changes and CIAI
training and deferred evaluation launchers. Reconciled `ta-dev` with upstream
`1630f34`, preserving the CIAI run record and the upstream DAPO and H200 work.
ShellCheck passed, as did all 16 TreeRL inference tests and six DAPO reporting
tests in the available TreeRL environment. The upstream changes did not alter
the training entry point or optimizer code.

2026-12-23 — The user requested MATH500 evaluations at updates 20, 50, 70
and 100. Added the CIAI evaluation wrapper with the locked uv environment,
CUDA 12.4 selection and one GPU per job, and extended the existing evaluator
launcher to accept these four steps. Shell checks and stubbed complete
500-question outputs passed for all four steps. The dependency submission
command is ready; no eval job was submitted from the other login account.

2026-12-23 — The user submitted job 517173 from the training account. At
14:30 Dubai time, 16 of 100 updates had completed, both actors had written
128 branch traces, and the update-10 model and optimizer checkpoint were
present. The training log was growing and contained no matched fatal errors.
CUDA 12.4 compiled FusedAdam successfully, and W&B logged to
https://wandb.ai/timur-aisin-mbzuai/mcts-icml/runs/seed45_tree_a100_517173-3956707738.
Run outputs: `$OUTPUT_ROOT/treerl/seed45_tree_a100_517173`; provenance includes
the source commit, diff, package versions, model hashes and GPU information.
CIAI sets `PrivateData=jobs`, so the other login account cannot query this job
through Slurm. The status was verified from the live output files.

2026-12-23 — Checked the TA login `.bashrc` and `dotfiles/env.sh`. They provide
the uv path and XDG cache location. The launcher now selects the previously
verified Spack CUDA 12.4 toolkit in place of the login's CUDA 12.0 default,
so an existing TA login can submit without manually exporting these variables.
The previous `actor.log` recorded CUDA 12.0 rejecting GCC versions above 12;
`actor124.log` recorded a successful FusedAdam build and optimizer step. Bash
syntax, ShellCheck, shfmt and simulated TA login settings passed.

2026-12-23 — Job 515230 exited before training on 2026-12-22 at 22:57 Dubai
time because the launcher bypassed the repository's `.env` and `OUTPUT_ROOT`
was unset. Removed the `/dev/null` override so the standard environment loader
reads `.env`. Bash syntax, ShellCheck, shfmt and loading the real `OUTPUT_ROOT`
with environment overrides passed. The Slurm queue for the training account was
empty when checked. No replacement job submitted.

2026-12-22 — The user selected `gpu-12` on CIAI. Set the Slurm account to
`faculty`, partition to `long`, and host RAM request to 220 GB, based on the
256 GB GPU nodes documented in the dotfiles cluster guide. Retained the
24-hour request. No job submitted.

2026-12-22 — Prepared a portable training-only Slurm launcher for the other
account. The agent used the original handoff's ten-update checkpoint interval,
optimizer saves and branch traces. The previous local 100-update proposal in
`layout-uv.md` used a 50-update save interval and separate evaluation jobs.
The new launcher uses the existing training entry point and disables the
evaluation hook and bucket mirroring. It records the source revision, diff,
model and dataset checksums, installed packages and GPU information. The pinned
lock, installed-package compatibility and training CLI import checks passed. The local environment
reported an editable `mcts-common` reinstall needed by `uv sync --check`.
Bash syntax, ShellCheck, shfmt, and stubbed success, GPU-check failure,
FusedAdam compilation failure, trainer failure and missing-checkpoint cases
passed. The stubs checked the actual training launcher arguments, including
the four-GPU layout and seed 45. No new GPU or Slurm job was run.

2026-12-22 — The user requested this handoff and the W&B changes. The H200 run
used `4929f22` plus the saved diff in `outputs/treerl/seed45_tree/provenance/`.
The training input was `datasets/train/minimal_1600.jsonl`. No A100 job submitted.
