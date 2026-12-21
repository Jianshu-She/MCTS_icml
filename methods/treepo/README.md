# TreePO and DAPO on Qwen2.5-7B

This directory contains the [pinned TreePO source](../../docs/agents/ta/knowledge/evaluation.md#treepo),
including verl, the native segment sampler and the DAPO trainer. Run the commands below from `methods/treepo/`.

## Environment

Use Linux x86-64 and CPython 3.12. GPU jobs require an NVIDIA GPU and driver compatible with PyTorch 2.6 CUDA 12.4.
The lock pins the official FlashAttention wheel for this Python, CUDA and PyTorch ABI.

```bash
uv sync --locked
uv lock --check
uv pip check
uv run --no-sync python -m unittest discover -s tests -v
```

The tests compose the Hydra configurations in memory and check prompt conversion and grading on CPU.
Use `--no-sync` after setup. With uv 0.13.16, checking the installed FlashAttention wheel can trigger a reinstall
because its filename includes the CUDA ABI suffix and its package metadata omits that suffix.

## Training inputs

The default input is the authors' [TreePO_data](https://huggingface.co/datasets/m-a-p/TreePO_data).
Set `DATA_DIR` to a local snapshot of that dataset. The default is `datasets/treepo/` under the shared dataset root.
The training files are `SimpleRL-simplelr_qwen_level3to5.train.parquet` and `DeepScaler.train.parquet`.
Validation uses `DeepScaler.aime.parquet` and `SimpleRL-simplelr_qwen_level3to5.test.parquet`.
Override `TRAIN_FILES` and `VAL_FILES` with Hydra lists of absolute Parquet paths to supply other splits.
Pin and record the data and model revisions for any reported experiment.

Preview the two commands without starting Ray, training or uploads.

```bash
DRY_RUN=1 uv run --no-sync training/train-7b.sh tree 42
DRY_RUN=1 uv run --no-sync training/train-7b.sh dapo 42
```

Removing `DRY_RUN=1` starts a single-node job. Defaults are `BASE_MODEL=Qwen/Qwen2.5-7B`, `GPUS_PER_NODE=8`,
`BATCH=512` prompts, `MINI_BATCH=32`, 16 trajectories per prompt, 20 epochs, `SAVE_FREQ=20`.
Set `UPDATES` for an explicit step limit. The seed controls data shuffling and the vLLM engine.
The training loop's periodic validation uses IID16 for both arms.

The launchers read the repository's [machine settings](../../.env.example). Runs go to
`$OUTPUT_ROOT/treepo/$RUN_NAME` or `outputs/$RUN_NAME` here. The default training run name is
`seed42_tree` or `seed42_dapo` for the commands above. The trainer automatically resumes existing checkpoints.
Use a fresh `RUN_NAME` when changing the recipe. Standalone evaluation accepts the exported checkpoint
`ckpt/global_step_<step>/actor/huggingface` under a run directory.

## Checkpoint evaluation

Convert the shared evaluation set once. This preserves question IDs and keeps gold answers out of prompts.

```bash
uv run --no-sync python -m inference.prepare_math datasets/eval/minimal_math500.jsonl outputs/math500.parquet
DRY_RUN=1 uv run --no-sync inference/eval-7b.sh /path/to/huggingface outputs/math500.parquet iid16 seed42_tree_u100_math500
DRY_RUN=1 uv run --no-sync inference/eval-7b.sh /path/to/huggingface outputs/math500.parquet tree16 seed42_tree_u100_math500
```

Use one run name per checkpoint, dataset and evaluation seed. Remove `DRY_RUN=1` to generate and score.
Repeat both procedures for the DAPO checkpoint. The default is one GPU with `EVAL_BATCH=16` and `EVAL_SEED=0`.
The model argument accepts a Hugging Face directory or model ID.

| Procedure | Candidates | Temperature |
| --- | ---: | ---: |
| `greedy` | 1 | 0 |
| `iid6`, `tree6` | 6 | 0.7 |
| `iid16`, `tree16` | 16 | 1.0 |

Both generators use a 1,024-token prompt limit and a 7,168-token response limit. TreePO branches at
512-token boundaries for up to 14 levels. Outputs in `eval/<procedure>/` include Hydra settings, generated
`responses.parquet`, per-question `scores.jsonl` and `summary.json` grouped by data source. The scorer expects
TreePO math data with `prompt`, `data_source` (e.g. `MATH` or `AIME`) and `reward_model.ground_truth`.

The summary reports mean path accuracy and, for sampled procedures, bootstrap majority accuracy as fractions.
The vote follows upstream TreePO's exact extracted-answer groups and 1,000 resamples per question (seed 42).
The project paper specifies symbolic grouping. Treat these as upstream recipe runs until the grading, training
splits and remaining paper settings are reconciled. Stored response lengths include shared prefixes.

### Released checkpoint comparison

For the original [TreePO Table 2](https://arxiv.org/pdf/2508.17445#page=8) comparison, use
`paper-iid16` and `paper-tree16` on the same MATH500 Parquet. Both require two GPUs and a
model supporting 18,432 tokens. Use the [released model](https://huggingface.co/m-a-p/TreePO-Qwen2.5-7B/tree/204250e4c87c6ba23bbefa819a4b340595cb8351).

Both modes use the [upstream evaluation example](https://github.com/multimodal-art-projection/TreePO/blob/f05552394e734ea2838cf9e3b8191f5093319dcf/recipe/treepo/run_treepo_eval.sh)
settings of temperature 0.6, top-p 1, 2,048 prompt tokens, 16,384 response tokens and tensor
parallelism 2. The tree uses eight 2,048-token segments, a branching factor of eight and at most
16 paths. The paper reports 85.34% for sequential sampling and 85.23% for this tree. Compare
against `100 * MATH["maj@16"]` in each summary. The paper does not specify every decoding setting.
