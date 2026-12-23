---
status: in progress
parent:
depends-on: [layout-uv]
updated: 2026-12-23
---

# TreeRL 1.5B training and checkpoint evaluation

## Problem

Reproduce seed 45 training, compare the checkpoints with the release, and use
the training traces to calibrate online branching.

## What we did

Job 25210 completed 100 optimizer updates on four H200 NVLs. The run folder
`outputs/treerl/seed45_tree/` holds the training sources, checkpoints, branch
traces and evaluation results. See the [W&B run](https://wandb.ai/timur-aisin-mbzuai/mcts-icml/runs/seed45_tree-3839171120)
and the [environment verification](layout-uv.md).

### Decisions

- The user chose the method-local OpenRLHF, four H200s and the repository's
  `outputs/` directory. The user selected updates 50 and 100 for HF and kept
  optimizer state on disk.
- The agent retained the 30-trajectory TreeRL sampling and state-value credit
  assignment. Threshold replay uses the recorded roots offline.
- The user chose IID16 on MATH500 at updates 20, 50, 70 and 100. In W&B, the user
  chose a group per base model, training method and GPU model. Keep training
  and inference runs separate inside it. The user chose a saved workspace view
  per group and explicitly ruled out separate summary runs.

## Next steps

Check job 25607 and both `step_100/online_{last10,fresh50}/verified.json`
receipts. Compare the four accuracies, root fork rates and generation costs.
Compare the saved weights with the released seed-45 tree at updates 20, 30 and 50.

## History

### 2026-12-23 — Checked the online evaluation scripts before commit

The user approved lint and documentation fixes. The preparation script now
writes the checksum manifest outside the directory being hashed and moves
it into place afterward. A temporary snapshot verified successfully and
matched the input manifest for job 25607. All 16 TreeRL inference tests and
the four simulated evaluations with mock W&B passed on CPU. The frozen job
sources are unchanged.

### 2026-12-23 — Added the fork-token visualization to the repository

The user requested the [quantile plotting script](../../../../methods/treerl/analysis/plot_branch_token_logprob_quantiles.py).
It reads the verified seed 45 traces from job 25210 and creates the output
directory. The earlier per-update CSV serves as an optional cross-check.
With and without that CSV, the three CSV outputs and PNG matched the saved
files byte for byte. The PDF matched after excluding its creation timestamp.
Generated files remain in `outputs/treerl/visuals/`.

### 2026-12-23 — Submitted step-100 online evaluation 25607

The user approved one job on one H200, eight CPUs, 64 GB and six hours.
Slurm accepted 25607 and initially reported pending for priority. The queued
script matched the source snapshot byte for byte. The two sources are the
last 10 updates of training job 25210 and 300 fresh roots on 50 prompts
from `minimal_1600.jsonl`. Each pair varies only the targeted fork rate,
50% or 95%. Actual MATH500 rates are measured over 1,000 roots per evaluation.

Single training seed 45, checkpoint 100. Single evaluation seed 20250906,
BF16 vLLM 0.8.5 V0, temperature 1.2, top-p 0.95, min-p 0, 1,024 tokens,
two roots, two children per triggering root, one vote over 2–6 paths,
no fallback. Run `444a8f5` plus the frozen diff in
`outputs/treerl/seed45_tree/eval/online-25210/provenance/run.diff`.
The launcher saves raw results under the adjacent `step_100/` directory
and adds metrics and files to the existing [inference run](https://wandb.ai/timur-aisin-mbzuai/mcts-icml/runs/eval-treerl-25210-25307-100).

### 2026-12-23 — Checked the single-checkpoint launcher and W&B reporting

The agent replaced the unused array draft with `online-checkpoints.sbatch`
for step 100 only. The launcher restarts the unchanged `latency.py` for
each threshold and calls `online_report.py` after each pair. The publisher
checks all 500 question IDs, path counts and cutoffs before updating the
existing step-100 run. Files and metrics use separate names per source.

`prepare-online.sh` saved commit `444a8f5`, the tracked and untracked diff,
frozen sources and checksums under `outputs/treerl/seed45_tree/eval/online-25210/provenance/`.
The step-100 weight and dataset hashes matched the earlier W&B evaluation.
Both shell scripts passed syntax checking. Ruff and all 15 CPU tests passed
in the snapshot. The offline test with simulated completions and W&B ran all
four sets of 500 IDs, checked 12 file round trips, preserved earlier scores
and rejected incomplete predictions. See `test_offline.py`, `offline-check.log`
and `offline-tests.log` beside the snapshot. No GPU results in these checks.

### 2026-12-23 — Prepared the approved two-source calibration

The user chose updates 91–100 and 50 prompts sampled from the training set
using frozen checkpoint 100. The user approved one H200 job with both 50%
and 95% fork targets for each source and four MATH500 evaluations. The agent
proposed six roots per prompt, selection and generation seed 20250906 and
the same strict online rule for both. The selected prompts share no exact
questions with MATH500. Three also occur in the last ten training updates.
Prompt mix and sample size differ, so the comparison cannot isolate policy drift.

`methods/treerl/inference/online_calibration.py` reproduced 480 and 911
forks in the final 960 roots at 4.893269062042236 and 2.382570743560791
nats. Ruff and 15 CPU tests passed, including a simulated sampler saving 300
roots. GPU sampling and the four accuracy measurements are pending.

### 2026-12-23 — Compared calibration windows for step 100

The user narrowed the online evaluation to checkpoint 100 and asked how much
training history to use. Job 25210 covered all 1,600 unique training prompts
exactly once across 100 updates. Every prompt hash matched the training file.
The agent replayed the first strict crossing of the threshold on each root.
The median and fifth percentile of the maximum eligible nonterminal surprisal
per root target 50% and 95% of roots branching. Each root has equal weight.

For each 10-update block from 51–60 through 91–100, the agent fit cutoffs
using only the preceding updates and measured the absolute error in fork
rate on that block. The last two columns average those five errors in
percentage points. The cutoffs shown use the corresponding window ending at
update 100. All comparisons use training traces from the same seed.

| History | Final roots | 50% cutoff (nats) | 95% cutoff (nats) | 50% error | 95% error |
|---|---:|---:|---:|---:|---:|
| Last 10 | 960 | 4.893269 | 2.382571 | 4.02 | 1.38 |
| Last 40 | 3,840 | 4.604148 | 2.394118 | 3.35 | 0.96 |
| All available | 9,600 | 5.395339 | 2.477315 | 5.19 | 1.33 |

TreeRL 1.5B, training seed 45, job 25210, `outputs/treerl/seed45_tree/calibration/`.
Both rank files matched their W&B hashes. A separate NumPy calculation agreed
with the strict replay and inclusive quantiles. Seven decoder tests and five
calibration tests passed on CPU. The final training traces use the policy
before update 100. These rates do not establish MATH500 performance.

### 2026-12-23 — Compared fork token log probability quantiles

The user requested the median and other quantiles for the existing mean plot.
The agent pooled 1,920 distinct fork positions per ten updates and used linear
interpolation. From updates 1–10 to 91–100, the median rose from −7.09 to
−4.08 nats, P10 from −13.54 to −13.25 and P90 from −2.67 to −2.48. The share
below −13 nats fell from 683/1,920 to 286/1,920. Prompts vary across updates.

Job 25210, single seed 45, same traces as the mean plot. Both rank hashes
matched the W&B receipt. The child split indices matched the two lowest
eligible log probabilities for all 9,600 roots. All 100 earlier means and
medians matched, and an independent calculation verified all 2,997 quantiles.
The PNG, PDF, CSVs and plotting script share the prefix
`outputs/treerl/visuals/treerl-branch-token-logprob-quantiles`. The CSVs
include both positions combined and each position separately.

### 2026-12-22 — Aligned the four accuracy axes

The user requested a shared y-axis and native W&B panels. The agent set
the four [TreeRL-H200](https://wandb.ai/timur-aisin-mbzuai/mcts-icml?nw=w5k8pyfgcjm)
scatter plots to 70–78% and verified the saved limits. All 16 scores fit
within that range (70.4–77.2%). The bar chart stayed unchanged.

### 2026-12-22 — Labeled Tree30 as maj@30

At the user's request, the agent changed the Tree30 plot title and comparison
series to “Tree30 · maj@30” in [TreeRL-H200](https://wandb.ai/timur-aisin-mbzuai/mcts-icml?nw=w5k8pyfgcjm).
Reloading the view confirmed that only those two labels changed.

### 2026-12-22 — Kept four accuracy plots in TreeRL-H200

At the user's request, the agent hid Tree16 mean@16 from the plots, comparison
chart and run table in [TreeRL-H200](https://wandb.ai/timur-aisin-mbzuai/mcts-icml?nw=w5k8pyfgcjm).
Reloading the layout confirmed that Greedy, Tree30, IID16 and Tree16 remain
together. All four checkpoint runs retain their original scores, including
mean@16. The evaluator takes one vote over all 30 paths for Tree30 and uses
bootstrap votes for IID16 and Tree16.

### 2026-12-22 — Moved Tree16 into the first TreeRL-H200 section

At the user's request, the agent moved both Tree16 plots into “MATH500 accuracy
by checkpoint” in [TreeRL-H200](https://wandb.ai/timur-aisin-mbzuai/mcts-icml?nw=w5k8pyfgcjm).
The first four plots are greedy, Tree30, IID16 and Tree16 maj@16, followed by
Tree16 mean@16. Reloading the saved layout confirmed all five axes and all
20 metric values across the four checkpoints. The filters, comparison chart
and run data stayed intact. No additional evaluation was submitted.

### 2026-12-22 — Verified all four Tree16 checkpoint runs

Job 25371 completed in 38 minutes and 20 seconds on one H200 NVL. The four
[MATH500 results](../knowledge/results.md#treerl-15b-checkpoint-validation) for
seed 45 agree with the [TreeRL-H200 workspace](https://wandb.ai/timur-aisin-mbzuai/mcts-icml?nw=w5k8pyfgcjm).
Recomputing maj@16 and mean@16 from the 500 prediction records per update matched
the reported scores at 20, 50, 70 and 100. All 12 downloaded files matched their
local copies in `outputs/treerl/seed45_tree/eval/tree16-25210/step_NNN/tree16/`.

### 2026-12-22 — Submitted Tree16 and extended TreeRL-H200

Single training seed 45, job 25210, MATH500 on H200 NVL. The [TreeRL-H200
workspace](https://wandb.ai/timur-aisin-mbzuai/mcts-icml?nw=w5k8pyfgcjm) reads
the final metrics from each checkpoint run.

Slurm job `25371` started [Tree16 validation](../knowledge/evaluation.md#paper-validation-on-math500)
on one H200 NVL on 2026-12-22. Scores were pending at submission. The four updates
run sequentially with evaluation seed 20250906, BF16, vLLM 0.8.5 V0, temperature
1.2, top-p 0.95, 1,024 tokens per path and 1,000 votes per question (seed 42).
The publisher adds both Tree16 scalars and files under `tree16/` to the same
inference runs. Check each `step_NNN/verified.json` for upload verification.
Logs and frozen scripts are under `outputs/treerl/seed45_tree/eval/tree16-25210/`
at `cfa8b2e` with the saved sources and diff in `provenance/`.

### 2026-12-22 — Shortened the saved workspace names

The user chose [TreeRL-H200](https://wandb.ai/timur-aisin-mbzuai/mcts-icml?nw=w5k8pyfgcjm)
and [DAPO-H200](https://wandb.ai/timur-aisin-mbzuai/mcts-icml?nw=kmsbsbayr83).
I renamed the existing views in place and verified that both IDs, filters and
panel layouts stayed unchanged. W&B returned the same three project views,
including the personal workspace.

### 2026-12-22 — Verified IID16 for TreeRL update 70

Update 70 scored 75.0012% (375,006 successful bootstrap votes out of 500,000).
The independent tally and all three downloaded files matched. Executing the
saved workspace filters returned the four TreeRL checkpoints in numeric order
and zero DAPO checkpoints. Greedy and Tree30 were available at all four steps.
IID16 was available at 20, 50 and 70 while 100 was still generating.

Same single-seed run as updates 20 and 50 at `4929f22`, training job 25210,
allocation 25330, W&B ID `eval-treerl-25210-25330-70`. Raw outputs in
`outputs/treerl/seed45_tree/eval/iid16-25330/step_070/`. The view check is
`check_workspace_results.py` in the parent folder.

### 2026-12-22 — Verified IID16 for TreeRL updates 20 and 50

The same single-seed IID16 evaluation scored 73.7402% at update 20 and 74.4452%
at update 50. The counts are 368,701 and 372,226 successful bootstrap votes out
of 500,000 per checkpoint. Both W&B runs retained their earlier scores and
history. All six downloaded files matched locally. A separate NumPy tally
reproduced the vote counts on all 1,000 question and checkpoint pairs.

Run at `4929f22` with the frozen inputs in
`outputs/treerl/seed45_tree/eval/iid16-25330/provenance/`. See the IID16 launch
entry for seeds, data and engine settings. Training job 25210, allocation 25330.
The raw files are in `step_020/` and `step_050/` alongside `check_checkpoint_metrics.py`.
W&B IDs `eval-treerl-25210-25330-20` and `eval-treerl-25210-25307-50`.

### 2026-12-22 — Pushed the W&B logging rules

The user requested a docs commit and push. Commit `8ce9a57` on `origin/ta-dev`
contains the [grouping, run name, scalar and saved workspace rules](../knowledge/results.md#wb-checkpoint-logging)
and the index link. The agent checked the staged diff and verified the remote
head over HTTPS after SSH host verification failed. Only these 46 documentation
lines were pushed. The launcher edits and experiment records remain local.

### 2026-12-22 — Saved checkpoint workspaces

The user requested one saved workspace per group. I saved the [TreeRL](https://wandb.ai/timur-aisin-mbzuai/mcts-icml?nw=w5k8pyfgcjm)
and [DAPO](https://wandb.ai/timur-aisin-mbzuai/mcts-icml?nw=kmsbsbayr83) H200 NVL
views using `wandb-workspaces==0.4.5`. Reloading both views verified their
group and inference filters, checkpoint order, pinned columns, three scatter
plots and comparison chart. DAPO has no training or evaluation runs yet.
The SDK returned metric objects on reload. Checking their names resolved the
first local comparison failure. No additional W&B runs.

The initial config merge retained the deleted run's links. Explicit nulls
cleared them. The five original IDs and scores matched `checkpoint-group.json`
and the saved configs. Step 20 initially returned HTTP 404 for the IID16 files.
Sending the SDK file completion event fixed the download. All three files matched
the originals. The publisher now sends this event on each upload.

### 2026-12-22 — Removed the summary run

The user requested no summary runs and approved deletion of the one created
earlier. The agent stopped only the overview process, saved its one point in
`eval/iid16-25330/last-overview.json` and deleted `math500-treerl-25210-25330`
without deleting artifacts. A new project query found only training and the four
checkpoint IDs in the group. The active publisher now writes only to those
checkpoint IDs. The offline test passed. Sampling continued on the same GPU.

### 2026-12-22 — Prefixed W&B display names

The user requested `training-` and `inference-` prefixes. The [group](https://wandb.ai/timur-aisin-mbzuai/mcts-icml/groups/Qwen2.5-Math-1.5B-Instruct-TreeRL-H200-NVL)
query confirmed `training-seed45_tree`, `inference-seed45_tree-MATH500-step-NNN`
for 020, 050, 070 and 100, and `inference-seed45_tree-MATH500-summary`.
All six IDs, original configs, finished scores and history lengths matched.
The summary returned to running when the first result was logged. Local receipt
in `eval/iid16-25330/names-verified.json`. Both launchers now prefix training names.

### 2026-12-22 — Updated W&B defaults in both training launchers

The agent applied the user's model, training method and GPU grouping to TreeRL
and DAPO. The TreeRL trainer reads the actor's GPU. The DAPO launcher uses its
existing GPU check and exports the W&B group and training job type. The chain
arm uses `RLOO`. Both keep explicit group overrides. No training settings changed.

Both launchers passed Bash syntax checks. The offline test
`eval/iid16-25330/test-training-groups.py` used simulated H200 NVL and
A100-SXM4-40GB devices, two types of group overrides and logging disabled.
It checked the TreeRL W&B initialization arguments and parsed DAPO's environment
with the installed SDK. No new training, Slurm jobs or W&B runs.

### 2026-12-22 — Grouped training and inference by model, method and card

The user clarified the W&B layout after the first grouping. A `parent_run_id`
config key only links runs. The [model group](https://wandb.ai/timur-aisin-mbzuai/mcts-icml/groups/Qwen2.5-Math-1.5B-Instruct-TreeRL-H200-NVL)
now contains training ID `seed45_tree-3839171120`, four checkpoint inference IDs
and the inference summary. A W&B group query confirmed all six IDs and both job
types. Finished runs retained their configs, scores and history lengths. W&B
briefly returned an empty group while indexing. It reported the waiting summary
as crashed even as the local client continued receiving HTTP 200 on heartbeats.

The original logging scripts and snapshots are under `iid16-25330/pre-model-gpu-group/`
and `before-model-group/`. The first metadata query requested an invalid response
field and failed before writing. The corrected query changed only grouping, job
type and the overview display name. The updated logging fixture passed. Sampling,
grading, model inputs and existing run IDs are unchanged.

### 2026-12-22 — Pushed probability trace collection

At the user's request I pushed `9cf98e8` to `origin/ta-dev` in merge `ea080af`.
The merge retained the [four-A100 pilot plan](https://github.com/Jianshu-She/MCTS_icml/blob/091c07db78536b40758f526c2af4ca4bbaef60d9/docs/agents/ta/work/layout-uv.md#next-steps)
from `091c07d`. The outgoing diff matched the five-file probability logging
commit byte for byte. The local and remote branch tips matched after the push.

### 2026-12-22 — Verified MATH500 for TreeRL update 70

[Update 70](https://wandb.ai/timur-aisin-mbzuai/mcts-icml/runs/eval-treerl-25210-25330-70)
scored 352/500 (70.4%) greedy and 375/500 (75.0%) Tree30. The two-step wrapper
exited successfully. I checked all four checkpoints against the same 500 question
IDs, grades, table entries, generation budgets and downloaded artifact files.

Run at `4929f22` plus `outputs/treerl/seed45_tree/eval/provenance-25330/eval.diff`,
training job 25210, allocation 25330, training seed 45, single evaluation seed
20250906, `datasets/eval/minimal_math500.jsonl`, H200 NVL, BF16, vLLM 0.8.5 V0.
Decoding settings match update 20. Raw files in `outputs/treerl/seed45_tree/eval/tree/step_070/`.

### 2026-12-22 — Grouped existing W&B checkpoint IDs

I initially scheduled new checkpoint runs for IID16. The user asked about the
existing runs. I stopped the waiting wrapper before sampling, preserved the
first publisher under `iid16-25330/previous-plan/` and changed the publisher to
add the metric and files to the original IDs. Sampling and scoring are unchanged.
Updates 20, 50 and 100 now share the group `TreeRL-1.5B-seed45-25210`.
Their original configs, final scores, history lengths and states matched the
snapshots under `iid16-25330/before-grouping/`. The [summary](https://wandb.ai/timur-aisin-mbzuai/mcts-icml/runs/math500-treerl-25210-25330)
links all four checkpoint IDs. Update 70 joins the group after verification.

### 2026-12-22 — Committed probability trace collection

At the user's request, local commit `9cf98e8` saves per-root token log
probabilities and branch outcomes with the pre-update policy step. Enable
`SAVE_BRANCH_TRACES=1` for tree training. The trace writer matches job 25210.
The agent moved the argument assignments below a debug print to keep the
7B patch applicable. The 7B setup, launcher checks and CPU mock rollouts
passed on an isolated copy of the commit. No new training or push.

### 2026-12-22 — Launched standard validation for four TreeRL checkpoints

The user approved MATH500 IID16 for updates 20, 50, 70 and 100 on the current GPU.
The launcher waits for update 70 to finish its README evaluation and release the
GPU. Each update uses 8,000 fresh responses and the same grader. For each question
the scorer clusters answers without the label and draws 1,000 bootstrap samples
of size 16. Ties favor the first cluster drawn, empty answers abstain and a draw
with no answers scores zero. The scorer matched TreePO's bootstrap and tie logic
on 35 CPU fixtures. Mock W&B checks covered all 500 question IDs and the four
checkpoint positions. These tests produced no online runs.

Run at `4929f22` plus `eval.diff` in `outputs/treerl/seed45_tree/eval/iid16-25330/provenance/`.
The directory contains the scripts, frozen TreeRL code and data, reference hashes
and manifest. Training job 25210, seed 45, allocation 25330, H200 NVL, BF16,
vLLM 0.8.5 V0, single generation seed 20250906, bootstrap seed 42 per question,
temperature 1.2, top-p 0.95, 1,024 response tokens, `datasets/eval/minimal_math500.jsonl`.
The four model checksums matched the earlier evaluations. W&B group
`TreeRL-1.5B-seed45-25210`, summary ID `math500-treerl-25210-25330`. The planned
`-stepN` run IDs were superseded before publication. Earlier greedy and Tree30 scores come from the verified
predictions for each checkpoint.

### 2026-12-22 — Documented model groups and checkpoint runs

The user requested separate TreeRL and DAPO groups. The [logging convention](../knowledge/results.md#wb-checkpoint-logging)
keeps all decoders for the same weights together and gives each trained model
an accuracy curve across updates. [Paper validation](../knowledge/evaluation.md#paper-validation-on-math500)
distinguishes IID16 and Tree16 from the existing README evaluations.

### 2026-12-22 — Verified MATH500 for TreeRL update 20

Resolved the interrupted evaluation by restarting the same scripts on the current
H200 NVL. [Update 20](https://wandb.ai/timur-aisin-mbzuai/mcts-icml/runs/eval-treerl-25210-25330-20)
scored 359/500 (71.8%) greedy and 381/500 (76.2%) Tree30. Both W&B accuracies and
counts matched on the third check. The 500 prediction rows matched the local grades
and the four downloaded files matched byte for byte. Update 70 started on the same GPU.

Run at `4929f22` plus `outputs/treerl/seed45_tree/eval/provenance-25330/eval.diff`,
training job 25210, allocation 25330, training seed 45, single evaluation seed
20250906, `datasets/eval/minimal_math500.jsonl`, BF16, vLLM 0.8.5 V0. Decoding settings
match job 25307. Raw results under `outputs/treerl/seed45_tree/eval/tree/step_020/`.

### 2026-12-22 — Compared mean log probability with mean probability

On the same 19,200 fork positions from job 25210, single seed 45, the mean
of `root_logprobs[split]` rose from −8.14 nats in updates 1–10 to −6.79 in
updates 91–100. Mean surprisal is the negative of this quantity. I verified
all 100 update means against the child split indices and reproduced the earlier
percentages by exponentiating each log probability before averaging. The new
PNG, PDF and CSV share the prefix `outputs/treerl/visuals/treerl-branch-token-logprob`.

### 2026-12-22 — Restarted the same evaluations in allocation 25330

The foreground launcher exited with code 143 during Tree30 generation for
update 20. No predictions were saved. The allocation remained active with
no GPU processes, and its memory controller recorded no OOM kills. The cause
of the termination is unknown. I preserved the log and partial files under
`eval/interrupted-25330-20/` and restarted the unchanged `provenance-25330/run.sh`
in a dedicated tmux session on the current GPU.

### 2026-12-22 — Plotted sampled-token probabilities at TreeRL forks

The user requested the mean probability at the actual training forks. I took
`exp(root_logprobs[split])` once per distinct position on each root. Both
positions matched the two lowest eligible sampled probabilities on all 9,600
roots. The mean across 19,200 positions was 3.00%. The first ten updates
averaged 2.43% and the final ten averaged 3.21%. Prompts differ across updates.

Single seed 45, job 25210, data and code as recorded below. I verified both
rank files against the W&B checksums and independently checked all 100 means
using the recorded child splits. The PNG, PDF and CSV share the prefix
`outputs/treerl/visuals/treerl-branch-token-probability`.

### 2026-12-22 — Moved both evaluations to the current GPU

The user requested the GPU in the active allocation. Slurm confirmed cancellation
of both tasks in array 25332. Update 20 stopped during greedy generation after
57 seconds, and update 70 never started. Neither produced predictions. The partial
files from update 20 are in `eval/cancelled-25332-20/`.

Started `outputs/treerl/seed45_tree/eval/provenance-25330/run.sh` directly in
allocation 25330 to evaluate updates 20 and 70 sequentially on one H200 NVL.
The evaluator, data, saved diff and decoding settings match the previous submission.
The new logs under `eval/` are `current-25330-{20,70}.log`. The W&B run IDs are
`eval-treerl-25210-25330-20` and `eval-treerl-25210-25330-70`.

### 2026-12-22 — Published the training traces and grouped W&B runs

The user requested the sampled-token statistics and separate training and
dataset-specific inference groups. The agent set the job types to `training` and
`inference`. The training group contains `seed45_tree-3839171120`. The
`inference-MATH500` group contains `pgzfndnc`, `quskj0lr` and both evaluations
from array 25307. The connection test stayed in `smoke`. Original metric values,
configuration, history lengths and finished states matched the pre-change records.

Both ranks in training job 25210 had eight prompts at each of 100 updates. The
[training files](https://wandb.ai/timur-aisin-mbzuai/mcts-icml/runs/seed45_tree-3839171120/files)
include 7,105,047 sampled-token log probabilities across 9,600 roots, masks and
branch outcomes. The summary includes a 100-row table and offline calibration
metrics. The first download returned 404. After the SDK upload completion notice,
all seven files downloaded with matching SHA-256 hashes. The receipt is
`outputs/treerl/seed45_tree/wandb-traces/verified.json`.

The 1.5B launcher and REINFORCE trainer now default to the training group.
Dry runs passed for tree, chain and a group override. The frozen publisher for
array 25332 already specifies the MATH500 inference group.

### 2026-12-22 — Submitted MATH500 for TreeRL updates 20 and 70

The user requested two more checkpoints of training job 25210. The frozen evaluator,
data, locked environment and decoding arguments match array 25307. Only the
checkpoint changes. Both exports passed the completion, configuration and tokenizer
checks. The launcher verifies the weights against a SHA-256 digest per update.

Run at `4929f22` plus `outputs/treerl/seed45_tree/eval/provenance-20-70/eval.diff`.
The same directory contains the frozen sources, data, launcher, publisher and checksums.
Training seed 45, single evaluation seed 20250906, `datasets/eval/minimal_math500.jsonl`,
BF16, vLLM 0.8.5 V0, one H200 per task. Greedy and Tree30 with M=6, N=2, L=1, T=2,
temperature 1.2 for Tree30, top-p 0.95 and 1,024 response tokens. Slurm `25332_20`
started on an H200 NVL and `25332_70` was queued. Output folders are
`outputs/treerl/seed45_tree/eval/tree/{step_020,step_070}/`. W&B run IDs
`eval-treerl-25210-25332-20` and `eval-treerl-25210-25332-70` use the current
`inference-MATH500` group of the earlier runs. The publisher checks both accuracies
in addition to the correct counts and artifact files.

### 2026-12-22 — Verified MATH500 accuracy for both TreeRL checkpoints

Slurm tasks `25307_50` and `25307_100` completed with exit code 0. Only the checkpoint
changed between evaluations of training job 25210. Both W&B runs have one history
row at step 0. The optimizer update is stored separately as `checkpoint_step`.

| Evaluation run | `math500/greedy_accuracy` | `math500/tree30_accuracy` |
| --- | ---: | ---: |
| [Update 50](https://wandb.ai/timur-aisin-mbzuai/mcts-icml/runs/eval-treerl-25210-25307-50) | 356/500 (71.2%) | 381/500 (76.2%) |
| [Update 100](https://wandb.ai/timur-aisin-mbzuai/mcts-icml/runs/eval-treerl-25210-25307-100) | 352/500 (70.4%) | 386/500 (77.2%) |

Pairing the saved grades by question ID, update 100 gained 13 correct answers and
lost 17 under greedy decoding. Tree30 gained 18 and lost 13. Two-sided exact
McNemar tests gave p = 0.585 and p = 0.473 respectively. These comparisons cover
one training run and one evaluation seed.

Both jobs passed the remote score check on the third attempt. I verified the W&B
summaries and histories against the saved grades. Each prediction table covered
the same 500 unique questions with 30 tree paths each. All four files per downloaded
artifact matched the originals byte for byte.

Run at `4929f22` plus `eval/provenance/eval.diff`, training seed 45, single evaluation
seed 20250906, `datasets/eval/minimal_math500.jsonl`, H200 NVL, BF16, vLLM 0.8.5 V0.
See the submission entry for decoding settings. Raw files and `verified.json` are
under `outputs/treerl/seed45_tree/eval/tree/{step_050,step_100}/`.

### 2026-12-22 — Reviewed TreeRL branch trace replay

The user paused the commit and push for review. The local draft
`methods/treerl/inference/calibrate_threshold.py` reproduces the offline replay on
job 25210's `outputs/treerl/seed45_tree/calibration/` traces. It fits the strict
first crossing of sampled-token surprisal to the earliest eligible maximum.
All 100 pre-update steps had eight prompts per rank on two ranks. All 9,600 roots
matched the recorded top-two fork sites. The cumulative threshold was 3.1000402
nats through updates 50 and 100. This checks split agreement only.

All 13 CPU tests and 500 synthetic comparisons against brute force passed. Ruff
flagged C408 in the new test. The draft accepted rank 0 alone as 100 updates.
Replaying a duplicated prompt at the same step failed after simulating a restart
that appended to the same file. These cases remain open for review.

### 2026-12-22 — Kept optimizer states on disk only

At the user's request I removed the four `*_optim_states.pt` shards for updates 50
and 100 from the HF bucket. The local shards matched the uploaded Xet hashes before
deletion and remain under `outputs/treerl/seed45_tree/ckpt/_actor_ckpt_global_stepN/`.
They total 37,049,213,568 bytes. All 28 remaining remote files matched the original
upload manifest by path, size and Xet hash. The bucket retains both model exports
and DeepSpeed model files. Resuming with Adam state requires the local checkpoints.

### 2026-12-22 — Submitted MATH500 on H200 for updates 50 and 100

The user requested H200 inference and W&B results for two checkpoints from training
job 25210. I used the earlier H200 evaluation settings, with greedy decoding and Tree30
on the same 500 questions. The evaluator and data checksums match job 25131. Single
evaluation seed 20250906, BF16, vLLM 0.8.5 V0, temperature 1.2 for Tree30, top-p 0.95,
1,024 response tokens, M=6, N=2, L=1, T=2. The repository grader and token charge
matching are unchanged.

Run at `4929f22` plus `outputs/treerl/seed45_tree/eval/provenance/eval.diff`, with
the sources and data frozen in the same folder. Slurm `25307_50` and `25307_100` each
request one H200 through `eval/evaluate.sbatch`. Results go to `eval/tree/step_050/`
and `eval/tree/step_100/` under the training run. The publisher checks the IDs, scores
and budgets, logs metrics, a table and a result artifact to `timur-aisin-mbzuai/mcts-icml`,
then checks the uploaded scores and downloads the files for comparison. The W&B run IDs
are `eval-treerl-25210-25307-50` and `eval-treerl-25210-25307-100`. An offline publisher
test passed on job 25131's saved predictions. Step 50 started on an H200 NVL while
step 100 waited for resources.

### 2026-12-22 — Uploaded updates 50 and 100 with optimizer state

The user selected these two updates from job 25210 and requested optimizer state and
a note on training hardware. Each exported model includes `training_info.json` with
the H200 NVL layout and weights checksum. Each DeepSpeed directory includes both
ZeRO-2 Adam partitions and the matching model, scheduler and step metadata.
I checked the step counters and Adam moment fields in the saved files.

The private HF bucket prefix is `hf://buckets/timur-aisin/MCTS/treerl/seed45_tree/ckpt/`.
For each selected update N, `_actor_global_stepN/` holds the 3.10 GB model export and
`_actor_ckpt_global_stepN/` holds the 21.61 GB DeepSpeed checkpoint, including 18.52 GB
of optimizer shards. A filtered `hf sync` uploaded 32 files totalling 49,431,017,289 bytes.
All paths, sizes and Xet hashes matched the local `hf-step50-step100-xet.json` manifest
in the run folder. No other updates were uploaded. All local files remain available.

### 2026-12-22 — Finished 100 updates on four NVIDIA H200 NVLs

Slurm job 25210 completed with exit code 0 after 5 h 11 min 34 s. The 1.5B TreeRL
training run used **four NVIDIA H200 NVL GPUs** on one node. Two GPUs ran the actor,
one the reference model and one the vLLM rollout engine. The earlier A100 checks were
separate. [W&B](https://wandb.ai/timur-aisin-mbzuai/mcts-icml/runs/seed45_tree-3839171120)
reports a finished run with 100 optimizer updates and 24,000 microsteps.
The final job checks passed for all ten model and DeepSpeed checkpoint pairs, the
final export and both ranks' calibration traces. The run directory is
`outputs/treerl/seed45_tree/`. The submission record below gives the code and data.

### 2026-12-21 — Submitted seed 45 TreeRL on four H200s

The user requested the method-local OpenRLHF, four H200s, training tests, launch, W&B logs
and optimizer saves. Their latest instruction defers HF uploads until they select checkpoints.
The job overrides `HF_BUCKET` with an empty value and runs the HF libraries offline.
The repository `.env` still contains the bucket for future use. Removed the stale root
`openrlhf/models` symlink, bytecode-only root directories and empty `table-a.log`.

I used the proposed 100-update tree-only schedule. `SAVE_OPTIMIZER=1` saves DeepSpeed
state with each ten-update checkpoint and at the last requested update. Fixed the existing
save block that referenced an undefined tag on non-save steps. The completion marker follows
all ranks' saves. W&B tracks microbatches and updates separately. `SAVE_BRANCH_TRACES=1`
writes each rank's root log probabilities, masks, prompt hash, pre-update step and branch
outcomes in `calibration/`. Rollout selection and credit assignment are unchanged.

Run at `4929f22` plus `outputs/treerl/seed45_tree/provenance/run.diff`. The batch job uses
the frozen method sources, training data and checksums there, with the locked
`methods/treerl/.venv`. Local Qwen2.5-Math-1.5B-Instruct, BF16, vLLM V0, 1,600 training
prompts, 16 prompts per update, 30 trajectories per prompt. Two actor ranks, one reference,
one rollout GPU. Slurm 25210, `outputs/treerl/seed45_tree/launch.sbatch`, 14-hour limit.
W&B project `timur-aisin-mbzuai/mcts-icml`, expected run ID `seed45_tree-3839171120`.
Queued for resources at submission. Live logging and multi-rank saves are unverified.

Checks under `outputs/treerl/check-25203/` used one allocated A100. A tiny Qwen model
completed three ZeRO-2 steps, reloaded step two with optimizer and scheduler, and exactly
reproduced the checked parameter at step three. One 1.5B training prompt passed Ray/vLLM
generation, grading, state-value credit and trace checks for all 30 paths. A separate 1.5B
actor test used two short synthetic microbatches for one optimizer step with offline W&B.
The launcher's parsed arguments, uv lock, eight CPU inference tests and W&B project read
access passed. No HF uploads or chain job.

### 2026-12-21 — Resolved HF authentication on this cluster

After the user logged in, the private bucket lookup succeeded and HF granted Xet write
authorization for `timur-aisin/MCTS` (HTTP 200). Under `uv run --locked`, the sync
script's filters and the standalone HF 2.8.0 CLI passed a dry run against
`treerl/seed45_tree`. The plan included dummy completed weights, their marker and
the log. It skipped incomplete weights and optimizer state. No uploads or deletions.

### 2026-12-21 — Checked the 1.5B launch settings and timed individual operations

The user chose the repository's `./outputs` directory on this cluster. The local, ignored
`.env` sets its absolute path and the agreed W&B and bucket destinations. Dry runs of both
arms on four and six GPUs resolved to `outputs/treerl/seed<S>_<arm>` and matching remote
run names. W&B project read access succeeded. Installed `huggingface_hub==2.8.0` as a
separate uv tool at the user's request. The training environment kept 0.36.2.

The initial bucket check returned HTTP 401 with no HF login. This shell has uv at
`.venv/bin/uv` in the repository root. The batch launcher needs that directory on PATH.
This cluster has four GPUs per H200 node. The paired launcher requests eight on one node.
In a stubbed failure test, training returned 3 and the paired script returned 0 after
the subsequent commands succeeded. It deletes local checkpoint and final directories
before retraining an arm missing its last weights file.

The agent timed generation on eight training prompts after one warmup, using the
label-free EPTree generator without voting and the independent sampler. One A100
averaged 12.66 s per prompt for 30 tree paths and 6.75 s for 16 independent responses.
Synthetic batch-one actor passes took 27.52 ms for a 1,152-token forward and
123.75 ms for a 1,024-token forward and backward. No optimizer updates, new Slurm
submissions or uploads. The distributed training pilot remains pending.

Run at `4929f22` with clean method code, scripts and data. Existing Slurm allocation
25203, A100-SXM4-40GB, local Qwen2.5-Math-1.5B-Instruct base, single seed 45,
`datasets/train/minimal_1600.jsonl`, `methods/treerl/uv.lock`, BF16 and vLLM V0.
Commands, measured times and estimation assumptions in `outputs/treerl-preflight-25203/`.
