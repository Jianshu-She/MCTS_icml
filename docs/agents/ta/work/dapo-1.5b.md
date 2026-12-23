---
status: in progress
parent:
depends-on: []
updated: 2026-12-23
---

# Qwen2.5-Math-1.5B-Instruct DAPO

## Problem

The user requested a DAPO comparison with [TreeRL job 25210](treerl-1.5b.md)
and HF uploads at updates 50 and 100. The user approved 100 updates and
MATH500 at updates 20, 50, 70 and 100 with greedy, Tree30, Tree16 and IID16.
The existing TreeRL chain arm uses RLOO.

## What we did

[The 1.5B setup](../../../../methods/dapo/README.md) uses the official verl 0.4.1 wheel
and the unmodified DAPO recipe from the same release.
The cancelled run's `outputs/dapo/seed45_dapo_1.5b/provenance/` directory holds
its original trainer, environment, input data, grader and launch configuration.

### Decisions

- The user chose DAPO and the comparison run. The agent matched seed 45, the initial model,
  training data, chat template, verifier, 1,024-token limits, temperature 1.2, top-p 0.95,
  AdamW betas 0.9 and 0.95, weight decay 0.1 and five warmup steps to a flat 1.5e-6.
- The user chose the official DAPO recipe. The agent pinned
  [verl v0.4.1](https://github.com/verl-project/verl/tree/8d9e350ea58c7ad4b50dd14d9dcb50577242c55f/recipe/dapo)
  for compatibility with vLLM 0.8.5 and the existing PyTorch 2.6.0 stack.
  [Appendix A](../../../../49567_Is_Tree_RL_Losing_to_Sta.pdf#page=12) specifies
  0.2/0.28 clipping, token-level loss, overlong reward shaping, dynamic sampling
  and zero KL and entropy regularization. It gives no commit for the recipe.
- The agent retained the 512-token overlength buffer with factor 1 from the draft.
  Each update matches TreeRL's 16 prompts × 30 trajectories.
  DAPO draws extra prompts to replace rejected groups, so generation cost can differ.
  The frameworks also differ, with FSDP on DAPO and DeepSpeed on TreeRL.
- Keep optimizer partitions local. Use the existing private bucket for HF model exports
  only (agent, following the final storage convention for job 25210).

## Next steps

Check Slurm 25595 and verify all four W&B runs at steps 20, 50, 70 and 100 for the
[TreeRL comparison](../knowledge/results.md#treerl-15b-checkpoint-validation).
Get explicit approval before any additional job.

## History

### 2026-12-23 — Preserved W&B metadata across verification retries

The user approved a fix after a simulated download timeout. A second Slurm
allocation rewrote `training_info.json` with the new job ID and failed the
artifact checksum. The [reporter](../../../../methods/dapo/inference/report.py)
now keeps the original file after publication and checks the other metadata
against the current inputs. The regression test failed before the fix and
passed afterward. It also rejects a changed dataset. All six DAPO CPU tests
passed with no network uploads. The frozen reporter for 25595 is unchanged.

### 2026-12-23 — Submitted MATH500 inference 25595

After the local checks passed, the agent submitted the user-approved replacement
for 25374 at 15:06 Dubai time. Slurm initially reported pending for priority.
Its saved script matched the tested copy. The job requests one H200, eight CPUs,
64 GB and six hours. Training 25373 had already finished. No training or HF
publication runs as part of this job.

Run at `444a8f5` plus `run.diff` in
`outputs/dapo/submissions/seed45_dapo_1.5b_verl/retry-25374/`.
That folder contains the launcher, pinned `EVAL_REPORT` and Slurm log
`eval-25595.log`. The original training snapshot supplies the MATH500 data,
TreeRL evaluator and Tree16 and IID16 validation. Training seed 45, eval seed
20250906, bootstrap seed 42, BF16, vLLM 0.8.5 V0 and all decoder settings
match the original plan. Expect `eval-dapo-25373-{20,50,70,100}` in
[DAPO-H200](https://wandb.ai/timur-aisin-mbzuai/mcts-icml?nw=kmsbsbayr83)
and `outputs/dapo/seed45_dapo_1.5b_verl/eval/dapo/step_NNN/verified.json`.

### 2026-12-23 — Resolved the checkpoint check that blocked 25374

The user requested a fix, tests and one inference rerun. The agent changed
the [launcher](../../../../methods/dapo/inference/eval-1.5b.sbatch) to check all
four exports before inference and identify failing shell commands. The
[reporter](../../../../methods/dapo/inference/report.py) validates safetensors
headers against the index and records the filenames and a streaming SHA-256
over their bytes in filename order. The single-file checksum stays the same.

Five CPU tests passed, as did Ruff, Bash syntax, a wrong-job-ID diagnostic,
the full four-checkpoint preflight and hashing all eight shards. The frozen
evaluator imported successfully and each exported tokenizer matched the
base model on all 500 prompts. Offline reporting reproduced all five TreeRL
metrics at each update from saved predictions. The four W&B inference IDs
were unused. Checks, saved scripts, source hashes and the Git diff from
`444a8f5` are in `outputs/dapo/submissions/seed45_dapo_1.5b_verl/retry-25374/`.
The original training snapshot and the failed submission are unchanged.

### 2026-12-23 — Restored the W&B history for training job 25373

The user chose to append updates 99 and 100 from `training.log` at the printed
precision and finish the [existing run](https://wandb.ai/timur-aisin-mbzuai/mcts-icml/runs/dapo-1b5-s45-25373).
The agent matched every printed metric for steps 1–98 to the original W&B rows
at three decimals. Both ranks' saved schedulers at 90 and 100 confirm the
constant 1.5e-6 learning rate that printed as 0.000. The run notes label the
rounded values and the estimated timestamps and runtimes from the logged
step durations. The summary and last step reached 100, state is `finished`,
and the full history and charts returned 100 distinct updates. The first 98
updates, config, group and run ID matched the backup. See `before.json`,
`verified-append.json` and `after.json` in
`outputs/dapo/seed45_dapo_1.5b_verl/wandb-recovery-25373/`.

At 14:38 Dubai time, `run.history(samples=500, pandas=False)` returned
100 matching rows. The W&B 0.28.0 `scan_history(use_cache=False)` read
198 rows with 100 distinct steps. Both copies of steps 1–98 matched the
original values. The Parquet export still contained steps 1–98 and W&B
reported live data. See `scan-check.json` in the same directory.

### 2026-12-23 — Verified training completion and diagnosed the evaluation failure

Slurm 25373 completed on two H200 NVLs in 2 h 18 min 43 s with exit 0.
In `outputs/dapo/seed45_dapo_1.5b_verl/`, `training.log` contains all 100
optimizer updates, `training.exit` is 0 and the latest checkpoint marker is 100.
The private HF bucket matched the sizes and Xet hashes in both receipts,
12 files each at 50 and 100. The submission entry below records the setup.

The [W&B run](https://wandb.ai/timur-aisin-mbzuai/mcts-icml/runs/dapo-1b5-s45-25373)
shows `crashed`. Its last heartbeat was at 06:56:08 Dubai time. Both the API
and local W&B file contain 98 history records. The file has no exit record.
verl 0.4.1 calls W&B finish from `Tracking.__del__`. The logs do not establish
why finalization failed.

Slurm started 25374 at 06:58:48, 26 seconds after training finished. Its
batch script exited 1 in the same second and left an empty log. Rechecking
the [launcher](../../../../methods/dapo/inference/eval-1.5b.sbatch#L43)
with training ID 25373 reproduced a silent failure at the single-file check
before Python starts. At all four updates the index lists two shards. Their
headers and lengths match all 339 indexed tensors. The [reporter](../../../../methods/dapo/inference/report.py#L106)
also assumes a single file when computing the checksum. No MATH500 inference
run exists in the DAPO group. Slurm shows 25571 cancelled before allocation.

### 2026-12-22 — Submitted training and dependent MATH500 validation

The user approved both jobs. Training 25373 requested two H200s, 24 CPUs and
144 GB for 14 hours. Evaluation 25374 requested one H200, eight CPUs and
64 GB for six hours, with `afterok:25373` and cancellation on invalid dependency.
Both were pending at submission. The scripts saved by Slurm matched the submitted files.

Run at `444a8f5` plus the saved diff, single training seed 45, Qwen2.5-Math-1.5B-Instruct,
`minimal_1600.jsonl`, [100 updates](../../../../methods/dapo/configs/dapo-1.5b.yaml),
BF16, verl 0.4.1, vLLM 0.8.5 V0. The [launcher](../../../../methods/dapo/training/train-1.5b.sh)
saves every ten updates and publishes model exports only at 50 and 100 to the private
bucket under `dapo/seed45_dapo_1.5b_verl/ckpt/`. Expected
[training run](https://wandb.ai/timur-aisin-mbzuai/mcts-icml/runs/dapo-1b5-s45-25373).
The submission record, source hashes, Git diff, Hydra preview and Slurm logs are in
`outputs/dapo/submissions/seed45_dapo_1.5b_verl/`. Runtime files go to
`outputs/dapo/seed45_dapo_1.5b_verl/`.

The [evaluation job](../../../../methods/dapo/inference/eval-1.5b.sbatch) uses TreeRL's
locked environment and evaluator with an added DAPO label. It uses evaluation seed
20250906, temperature 1.2 for sampling, top-p 0.95, 1,024 tokens per path and
1,000 bootstrap draws with seed 42 for IID16 and Tree16. The agent added both
Tree16 charts to [DAPO-H200](https://wandb.ai/timur-aisin-mbzuai/mcts-icml?nw=kmsbsbayr83)
and verified the saved view. Expected inference IDs are `eval-dapo-25373-{20,50,70,100}`.

Offline checks reproduced all five stored TreeRL scores at each update from
per-question records. Regrading 80 examples matched the original votes. The
W&B query confirmed all four baseline runs and the private HF target paths were free.
GPU memory and DAPO results remain unverified.

### 2026-12-22 — Pinned upstream verl and verified the 1.5B setup offline

The agent compared the three recipe files and all 259 packaged framework files
with upstream commit `8d9e350ea58c7ad4b50dd14d9dcb50577242c55f`. All matched.
The user approved the upstream setup. The agent chose the fresh run name
`seed45_dapo_1.5b_verl` so the cancelled run's snapshot stays intact.

`uv sync --locked`, dependency checks, FSDP and vLLM imports, Ruff, ShellCheck
and Hydra previews for 1, 2 and 4 GPUs passed. All 1,600 prompts, token IDs and
labels matched the TreeRL inputs. The verifier, starting model hashes and learning
rate schedule passed. With mock workers, two generation batches yielded 16 groups
of 30 for one simulated update. The offline publisher test used the TreeRL step 50
and 100 exports, verified their recorded Xet hashes and skipped repeat uploads.
No jobs, GPU training, W&B runs or real uploads took place during these checks.

### 2026-12-22 — Chose upstream verl for DAPO

The user selected the official recipe referenced in Appendix A. The agent's
previous choice was TreePO's modified copy from `4be24ee`. The earlier checks
apply only to that copy. No training scripts changed and no jobs were submitted.

### 2026-12-22 — Matched the project's W&B grouping

The user requested [groups by model, method and GPU](../knowledge/results.md#wb-checkpoint-logging).
The launcher uses the detected card and `DAPO` for the group and sets the
training job type. The [offline launcher checks](treerl-1.5b.md#2026-12-22--updated-wb-defaults-in-both-training-launchers)
passed. The training command remains a draft. No job was submitted.

### 2026-12-22 — Placed the 1.5B scripts under methods/dapo

The user requested the method layout. The agent kept the cancelled snapshot intact,
linked to the existing TreeRL verifier and split the Slurm wrapper from the training
command. The wrapper takes its GPU count from the allocation. The trainer source is
still separate. Dry runs for 1, 2 and 4 GPUs composed against the frozen trainer
matched the draft after accounting for paths and GPU count. The shared input
converted to identical Parquet bytes. Verifier examples, offline HF checks with
mock storage, shell syntax and Ruff passed. No new jobs or uploads.

### 2026-12-22 — Cancelled the pending DAPO job at the user's request

I submitted the debug and training jobs before agreeing on the specific runs with
the user. I cancelled training job 25343 at 16:18 Dubai time. Debug job 25339 had
already been cancelled. Slurm accounting confirmed both had no start time and zero
elapsed time. Neither ran training or uploaded checkpoints. The scripts remain in
the run directory for review. No replacement was submitted.

### 2026-12-22 — Verified the queued script and GPU imports

The live H200 NVL environment loaded FlashAttention 2.7.4.post1, PyTorch 2.6.0+cu124,
vLLM 0.8.5, the FSDP workers and W&B 0.28.0. See `imports.log`. The one-step
debug allocation 25339 was estimated to start after its deadline. I cancelled it
while pending. No GPU update ran. Both the frozen file checksums and starting
model checksums passed. Training job 25343 remained pending with no dependencies.

### 2026-12-22 — Submitted DAPO for 100 updates

Slurm 25343 requested four H200s on one node for up to 14 hours. The job was
pending at submission. The script stored by Slurm matched `launch.sbatch` by SHA-256.
Single seed 45, 480 trajectories per update, BF16 rollouts with vLLM 0.8.5 V0,
Qwen2.5-Math-1.5B-Instruct and the training data and verifier from 25210.
The environment is locked in `provenance/methods/treepo/uv.lock`.
Run sources at `4be24ee` plus `provenance/run.diff`, with `provenance/files.sha256`,
`model.sha256` and `resolved.yaml` in the snapshot. Expected [W&B run](https://wandb.ai/timur-aisin-mbzuai/mcts-icml/runs/dapo-1b5-s45-25343).
Logs in `outputs/dapo/seed45_dapo_1.5b/{slurm-25343.log,training.log,upload.log}`.

`publish.py` checks verl's completion marker and exports at updates 50 and 100.
It verifies file sizes and Xet hashes at
`hf://buckets/timur-aisin/MCTS/dapo/seed45_dapo_1.5b/ckpt/global_step_{50,100}/actor/huggingface/`.
The private bucket granted write authorization. A mock publisher test used the
existing TreeRL exports and their recorded hashes. The DAPO driver passed a
synthetic two-batch refill test, retaining 16 groups of 30 trajectories for one
mock update. The separate GPU check was still pending when 25343 entered the queue.

### 2026-12-22 — Checked the inputs and submitted a startup test

The 1,600 prompt hashes matched the two ranks' traces from 25210. All 1,600 sets of
prompt token IDs matched the frozen TreeRL tokenizer path, with labels intact after
Parquet conversion. The verl trainer, verifier examples and learning rate schedule
passed CPU checks. The locked uv environment passed `uv pip check` for 205 packages.
Slurm 25339 requested one H200 for a one-step debug run without W&B or HF uploads.
See `check.log`, `resolved.yaml` and `debug.sbatch` in the run directory.
