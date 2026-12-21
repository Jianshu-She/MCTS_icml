# MCTS_icml agent docs

Agents start at [index.md](index.md).

## Project brief

The [repository README](../../../README.md) asks whether tree training hurts greedy accuracy while preserving or improving tree-vote accuracy relative to chain training.

- **Primary measure** — Count correct answers on the same 500 MATH500 questions. Compare tree-trained minus chain-trained counts under greedy decoding (C − A) and Tree30 (D − B). The pattern of interest is C − A < 0 and D − B ≥ 0.
- **Baselines** — Match the chain-trained checkpoint by training seed and update. Run `python methods/treerl/inference/summarize.py` from the repository root to read the external reference counts in [results/math500](../../../methods/treerl/results/math500/).
- **Latency study** — The separate [latency protocol](../../../methods/treerl/inference/LATENCY.md) reports accuracy within response-time limits. The 7B DAPO checkpoint is provisional.

Change this brief only with explicit user approval and record the reason in the related feature file.

## Map

- [Index](index.md) lists active work and reading by task.
- [Backlog](TODO.md) records deferred problems.
- [Knowledge](knowledge/) describes the evaluation procedures.
- [Work](work/) holds feature decisions, history and run records.
- [Research](research/) is reserved for investigations started by the user.
