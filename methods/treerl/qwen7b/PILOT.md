# Time three TreeRL updates on Jebel

Choose one model for a single four-H200 job. The pilot measures the first three updates
of the 100-update schedule and saves a checkpoint at step 3. It never schedules a second
job. For full training see the [7B profiles](H200.md#7b-profiles) or the
[eight-hour 14B job](../../../docs/treerl-14b-h200.md).

| Profile | Model | Optimizer | RAM |
| --- | --- | --- | ---: |
| `r1` | DeepSeek-R1-Distill-Qwen-7B, native template | GPU Adam | 256 GiB |
| `m7i` | Qwen2.5-7B-Instruct, Math system prompt | GPU Adam | 256 GiB |
| `q14` | [Qwen2.5-14B-Instruct](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct/tree/cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8), native template | CPU Adam offload | 512 GiB |

Use `r1` to time the paper's 7B base or `m7i` for the draft's model. Use `q14`
to estimate the feasibility of 14B with offload. It uses public Instruct weights as a
proxy for the [authors' separately fine-tuned model](https://arxiv.org/pdf/2506.11902#page=6).
Response lengths and optimizer placement can materially change runtime.

## Import the commit

Use a `treerl-h200-pilot.bundle` that includes the GNU patch fix at `d400433`.
Copy it to your cluster home. In the main checkout used for
job 25210, with commit `4929f22` in its history, run these commands once in Bash.

```bash
git bundle verify "$HOME/treerl-h200-pilot.bundle" &&
git fetch "$HOME/treerl-h200-pilot.bundle" refs/heads/feat/treerl-7b-h200 &&
git merge-base --is-ancestor d400433 FETCH_HEAD &&
git worktree add --detach .worktrees/treerl-h200-pilot FETCH_HEAD &&
install -m 600 .env .worktrees/treerl-h200-pilot/.env &&
cd .worktrees/treerl-h200-pilot
```

Check the copy of `.env` for `WANDB_PROJECT` and an absolute `OUTPUT_ROOT` outside
the worktree. Values are literal, without quotes. Use the existing W&B credentials or
set `WANDB_MODE=offline`. Leave the checkout unchanged while the job runs.

The launcher uses Bash and Python 3.9+ on the login node. The job runs the locked
`uv` install, the CUDA extension build and model staging on the compute node.
See [cluster prerequisites](H200.md#prepare-a-fixed-checkout). For `q14`, budget
roughly 400 GB of storage for the snapshot, optimizer state, exports, caches and logs.
For cached weights, set `QWEN14B_INSTRUCT` to the pinned snapshot directory.
Otherwise the compute job fetches about 30 GB for that model on a cold cache.
Startup counts toward the time limit.

## Preview and submit

Use the cluster's current hourly rate for the **whole allocation**, including all four
GPUs and any CPU or memory charges. If only GPU time is billed, multiply the per-GPU
hourly rate by four. A 14B example follows. Set `profile=r1` or `profile=m7i` for 7B.

```bash
profile=q14
launcher=methods/treerl/qwen7b/training/submit-h200.sh
read -r -p 'Credits per hour for this entire job? ' rate
bash "$launcher" "$profile" pilot 100 45 "$rate"
```

This prints the time limit and projected maximum cost. The limit in whole minutes is
`min(180, floor(49 × 60 / rate))`, reserving one credit toward a 50-credit budget.
This assumes proportional billing. Check any minimum billing period or rounding rule
before submitting. Slurm enforces a time limit and cannot guarantee the bill.

To submit the single job after reviewing the preview, run this in the same shell.

```bash
bash "$launcher" "$profile" pilot 100 45 "$rate" --submit
```

## Read the estimate

The launcher prints the job ID and report path. For `q14`, look under
`$OUTPUT_ROOT/treerl/tree14b-q14-8k-100-seed45-pilot-<jobid>/`. The Slurm log is
`slurm-<jobid>.out` in the submission directory.

- `timing.jsonl` records startup, rollout and scoring, optimization, and logging or saving
  as each phase finishes. If time runs out, check this file and the Slurm log.
- `timing.json` reports the estimated hours and credits through the step-100 checkpoint.
  It counts startup once, update 1 once, the mean of updates 2 and 3 another 99 times,
  90 ordinary logging intervals and 10 saves. It excludes queue time, the duplicate
  final export and validation. Two warm updates give a rough estimate.
- `success` contains the commit after verification of exports, optimizer state, rollout
  traces, the local W&B record and one short diagnostic decode. A timing report may
  survive an interrupted verification. The pilot cannot unlock a full training run.

All profiles use seed 45, 16 MATH prompts per update, EPTree (6,2,1,2), 30 paths per
prompt, a 1,024-token prompt budget and an 8,192-token response cap. The learning rate
is 1.5e-6 after warmup, temperature 1.2 and top-p 0.95. The `q14` and `r1` profiles use
KL 1e-4 and min-p 0. The `m7i` profile uses KL 0 and min-p 0.05. Two GPUs each share an
actor and reference rank, and the other two run one vLLM engine each. All use BF16,
ZeRO-2 and gradient checkpointing.
