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

![mismatch checkpoints](qwen7b/analysis/mismatch_checkpoints.png)

## Train

```bash
pip install -r requirements.txt
# 1.5B (code at the repo root): arm, seed
training/train.sh tree 44
# 7B: build the patched code once, build the base model view, then variant (m7i | m7p | lr5), arm, seed
qwen7b/setup_code.sh
QWEN7B_INSTRUCT=<Qwen2.5-7B-Instruct> QWEN_MATH7B_INSTRUCT=<Qwen2.5-Math-7B-Instruct> \
  python3 qwen7b/training/build_mathsys_view.py models/Qwen2.5-7B-Instruct-mathsys
BASE_MODEL=models/Qwen2.5-7B-Instruct-mathsys GPUS=0,1,2,3 qwen7b/training/train.sh lr5 tree 42
```

## Evaluate

```bash
# 1.5B
inference/eval_run.sh tree outputs/seed44_tree
# 7B: one checkpoint on one set (math500 | heldout500 | ext), then screen, confirm and plot
qwen7b/eval/eval.sh lr5 qwen7b/outputs/lr5/seed42_tree/ckpt/_actor_global_step70 ext qwen7b/outputs/lr5/seed42_tree tree 70
python3 qwen7b/analysis/screen.py --root qwen7b/outputs/lr5 --updates 100
python3 qwen7b/analysis/convince.py --root qwen7b/outputs/lr5 --pair seed42_tree@70:seed42_tree@60
python3 qwen7b/analysis/plot_mismatch.py
```

`qwen7b/README.md` lists the 7B files and variants. Apache License 2.0, inherited from TreeRL and OpenRLHF (`LICENSE`,
`NOTICE`).
