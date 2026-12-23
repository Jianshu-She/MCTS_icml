# Tree-trained vs chain-trained policies under flat and tree deployment

We train the same model with RL on math in two ways, tree rollouts (EPTree, [TreeRL](https://github.com/THUDM/TreeRL))
and independent chain rollouts, and evaluate every checkpoint two ways: greedy decoding (flat deployment) and a
30-path EPTree majority vote (Tree30, tree deployment). A *mismatch* pair is two checkpoints where the candidate is
worse under greedy but not worse under Tree30, so the two deployments rank them in opposite orders. Pairs are found on
a screen set and must pass a confirmation set with rules fixed in advance, under both a stored and a strict grader.

## Released mismatch checkpoints

| # | Model | Candidate vs reference | Status |
| --- | --- | --- | --- |
| 1 | Qwen2.5-Math-1.5B-Instruct | [`seed44/tree_step40`](https://huggingface.co/Jianshu001/tree-vs-chain-qwen2.5-math-1.5b/tree/main/seed44/tree_step40) vs [`seed44/tree_step20`](https://huggingface.co/Jianshu001/tree-vs-chain-qwen2.5-math-1.5b/tree/main/seed44/tree_step20) | confirmed on Olympiad473 (greedy −10, Tree30 +8) |
| 2 | Qwen2.5-Math-1.5B-Instruct | [`seed45/tree_step50`](https://huggingface.co/Jianshu001/tree-vs-chain-qwen2.5-math-1.5b/tree/main/seed45/tree_step50) vs [`seed45/chain_step50`](https://huggingface.co/Jianshu001/tree-vs-chain-qwen2.5-math-1.5b/tree/main/seed45/chain_step50) | confirmed on Olympiad473 (−3, +6) |
| 3 | Qwen2.5-Math-1.5B-Instruct | [`seed46/chain_step30`](https://huggingface.co/Jianshu001/tree-vs-chain-qwen2.5-math-1.5b/tree/main/seed46/chain_step30) vs [`seed46/chain_step10`](https://huggingface.co/Jianshu001/tree-vs-chain-qwen2.5-math-1.5b/tree/main/seed46/chain_step10) | confirmed on Olympiad473 (−3, +5) |
| 4 | Qwen2.5-7B-Instruct | [`seed42/chain_step10`](https://huggingface.co/Jianshu001/tree-vs-chain-qwen2.5-7b-instruct/tree/main/seed42/chain_step10) vs base | confirmed on MATH-held-out 500 (−6, +8); does not replicate on MATH-ext 1704 |
| 5 | Qwen2.5-7B-Instruct | [`seed45/tree_step60`](https://huggingface.co/Jianshu001/tree-vs-chain-qwen2.5-7b-instruct/tree/main/seed45/tree_step60) vs [`seed45/chain_step60`](https://huggingface.co/Jianshu001/tree-vs-chain-qwen2.5-7b-instruct/tree/main/seed45/chain_step60) | confirmed on MATH-held-out 500 (−5, +10); does not replicate on MATH-ext 1704 |
| 6 | Qwen2.5-7B-Instruct, LR 5e-6 | [`lr5_seed42/tree_step70`](https://huggingface.co/Jianshu001/tree-vs-chain-qwen2.5-7b-instruct/tree/main/lr5_seed42/tree_step70) vs [`lr5_seed42/tree_step60`](https://huggingface.co/Jianshu001/tree-vs-chain-qwen2.5-7b-instruct/tree/main/lr5_seed42/tree_step60) | confirmed on MATH-held-out 500 (−22, 0); replicates in direction on MATH-ext 1704 (−16, +7; p 0.16 / 0.08 alone, pooled p 0.02) |

Differences are in questions, stored grader. 1.5B: trained on `datasets/train/minimal_1600.jsonl`, screened on MATH500,
confirmed on Olympiad473. 7B: trained on 1,600 MATH-train problems, screened on MATH500, confirmed on 500 other
MATH-test problems, then re-tested on the 1,704 remaining MATH-test problems. The model cards
([1.5B](https://huggingface.co/Jianshu001/tree-vs-chain-qwen2.5-math-1.5b),
[7B](https://huggingface.co/Jianshu001/tree-vs-chain-qwen2.5-7b-instruct)) have the full settings and numbers.

![mismatch checkpoints](methods/treerl/qwen7b/analysis/mismatch_checkpoints.png)

## Layout

The released results above use TreeRL. Each method has its own launchers, `pyproject.toml`
and `uv.lock`. Use its directory as the working directory for experiments.

| Method | Training options | Evaluation |
| --- | --- | --- |
| [TreeRL](methods/treerl/) | EPTree or independent chains with OpenRLHF | Greedy, Tree30 and latency procedures |
| [DAPO](methods/dapo/) | 1.5B independent rollouts with verl | MATH500 greedy, Tree30, Tree16 and IID16 in the TreeRL environment |

[`common/`](common/) holds code shared by the methods and is installed editable in each environment.

## Install

Install [uv](https://docs.astral.sh/uv/). From the repository root, choose the method you need.

```bash
(cd methods/treerl && uv sync --locked)
(cd methods/dapo && uv sync --locked)
```

For TreeRL on GPU nodes, set `CUDA_HOME` before importing DeepSpeed, for example with
`module load nvidia/cuda/12.0`.

Machine-specific settings go in `.env` at the repository root (git-ignored; copy [`.env.example`](.env.example)):
where outputs go (`OUTPUT_ROOT`), wandb logging (`WANDB_PROJECT`, `WANDB_ENTITY`, after `wandb login`) and mirroring
runs to a Hugging Face bucket (`HF_BUCKET`, after `uv tool install huggingface_hub` and `hf auth login`). Without it,
outputs stay in `methods/<method>/outputs` and nothing is uploaded.

## Train TreeRL

Run from `methods/treerl/`:

```bash
# 1.5B: arm, seed; or both arms and their evaluation for one seed on an 8-GPU node
uv run training/train-1.5b.sh tree 44
sbatch training/tree-vs-chain-1.5b.sbatch 44
# 7B: build the patched code once, build the base model view, then variant (m7i | m7p | lr5), arm, seed
qwen7b/setup_code.sh
QWEN7B_INSTRUCT=<Qwen2.5-7B-Instruct> QWEN_MATH7B_INSTRUCT=<Qwen2.5-Math-7B-Instruct> \
  uv run qwen7b/training/build_mathsys_view.py models/Qwen2.5-7B-Instruct-mathsys
BASE_MODEL=models/Qwen2.5-7B-Instruct-mathsys GPUS=0,1,2,3 uv run qwen7b/training/train-7b.sh lr5 tree 42
```

## Evaluate TreeRL

Run from `methods/treerl/`:

```bash
# 1.5B
uv run inference/eval-1.5b.sh tree outputs/seed44_tree
# 7B: one checkpoint on one set (math500 | heldout500 | ext), then screen, confirm and plot
uv run qwen7b/eval/eval-7b.sh lr5 qwen7b/outputs/lr5/seed42_tree/ckpt/_actor_global_step70 ext qwen7b/outputs/lr5/seed42_tree tree 70
uv run qwen7b/analysis/screen.py --root qwen7b/outputs/lr5 --updates 100
uv run qwen7b/analysis/convince.py --root qwen7b/outputs/lr5 --pair seed42_tree@70:seed42_tree@60
uv run qwen7b/analysis/plot_mismatch.py
```

[`methods/treerl/qwen7b/README.md`](methods/treerl/qwen7b/README.md) lists the 7B files and variants. Apache License 2.0, inherited from TreeRL and OpenRLHF (`LICENSE`,
`NOTICE`).
