# DAPO on Qwen2.5-Math-1.5B-Instruct

Start with [the 1.5B configuration](configs/dapo-1.5b.yaml). The
[launcher](training/train-1.5b.sh) supplies paths, resources and logging settings.

## Source

[verl v0.4.1](https://github.com/verl-project/verl/tree/8d9e350ea58c7ad4b50dd14d9dcb50577242c55f/recipe/dapo)
provides both the framework and recipe. [uv.lock](uv.lock) pins the framework wheel.
The wheel omits the recipe, so this directory includes three unmodified files from
commit `8d9e350ea58c7ad4b50dd14d9dcb50577242c55f`.

| Upstream file | Purpose |
| --- | --- |
| [main_dapo.py](recipe/dapo/main_dapo.py) | Configure Ray workers, tokenizer and reward manager |
| [dapo_ray_trainer.py](recipe/dapo/dapo_ray_trainer.py) | Generate, filter and update the policy |
| [dapo_trainer.yaml](recipe/dapo/config/dapo_trainer.yaml) | Extend verl's PPO defaults for DAPO |

See the [upstream license](recipe/LICENSE) and [notice](recipe/Notice.txt).
[Appendix A](../../49567_Is_Tree_RL_Losing_to_Sta.pdf#page=12) specifies the recipe
and algorithm settings. The release and 512-token overlength buffer are local choices.

## Compare with TreeRL job 25210

The [converter](training/prepare.py) uses the shared 1,600 training prompts and labels.
The [reward adapter](training/reward.py) calls [TreeRL's verifier](training/math_verifier.py).
Seed 45 controls prompt shuffling and vLLM sampling. Both methods use the same starting
model, 1,024-token prompt and response limits, temperature 1.2 and top-p 0.95.

Each of 100 updates uses 16 retained prompts with 30 solutions each. DAPO replaces
groups whose solutions are all correct or all incorrect. It can generate more than
480 solutions per update. The methods match the number of trajectories used for
optimization. Their generated token counts and GPU costs can differ.

## Inspect the configuration

From `methods/dapo/`, install the locked environment and print the resolved Hydra
configuration. The two GPUs here are an example. This preview starts no Ray workers,
creates no run directory and makes no uploads.

```bash
uv sync --locked
DRY_RUN=1 GPUS_PER_NODE=2 training/train-1.5b.sh
```

The [Slurm wrapper](training/train-1.5b.sbatch) expects this directory as its submission
directory and takes the GPU count from the allocation. Set the resource request separately.
The launcher reads [repository settings](../../.env.example). `BASE_MODEL` defaults to
`models/Qwen2.5-Math-1.5B-Instruct` at the repository root.

## Checkpoints

The default run name is `seed45_dapo_1.5b_verl`. The launcher creates a fresh directory
under `$OUTPUT_ROOT/dapo/` or `methods/dapo/outputs/`. It saves the source, launch
command, dataset, lockfile and Git diff in `provenance/`. Evaluation runs separately.

With `HF_BUCKET` set, the [publisher](training/publish.py) uses the standalone HF client
(`HF_PYTHON`) to verify each completed export by file size and Xet hash. It writes the
model, tokenizer and training metadata to the private bucket under
`dapo/$RUN_NAME/ckpt/global_step_{50,100}/actor/huggingface/`. Optimizer shards stay local.

## Check MATH500 inputs

The [evaluation launcher](inference/eval-1.5b.sbatch) uses TreeRL's Python
environment. From `methods/dapo/`, install it and check the completed training
run on CPU. Set `TRAIN_JOB_ID` to the training job and `RUN_NAME` if you
changed the default.

```bash
uv sync --project ../treerl --locked
SLURM_SUBMIT_DIR="$PWD" TRAIN_JOB_ID=25373 CHECK_ONLY=1 bash inference/eval-1.5b.sbatch
```

The check reads the headers of the single weights file or every shard in
`model.safetensors.index.json` at updates 20, 50, 70 and 100. The reporter records
the filenames in order and a single SHA-256 over their concatenated bytes.
The evaluator and dataset come from the training snapshot. To pin the reporter
for a queued job, export `EVAL_REPORT` with the absolute path to a saved copy
of [report.py](inference/report.py). It defaults to the current checkout.

The full job publishes one W&B run per checkpoint. Set `WANDB_ENTITY` and
`WANDB_PROJECT` and log in before submission. The CPU check skips publication.
If verification is interrupted after upload, keep `published.json` and
`training_info.json` together. A retry checks the original artifact and
preserves the allocation ID recorded at publication.
