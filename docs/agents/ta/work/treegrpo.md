---
status: done
parent: methods
depends-on: []
updated: 2026-12-21
---

# Tree-GRPO

**Outcome** — Native tree, chain and greedy retrieval launchers passed the 2026-12-21 CPU checks below.

## Problem

Bring the retrieval-based agent method into its own environment alongside TreePO and TreeRL.

## What we did

The [method guide](../../../../methods/treegrpo/README.md) covers HotpotQA preparation, the optional
retriever environment, Qwen2.5-3B training, FSDP checkpoint merging and standalone validation.

### Decisions

- Agent selected AMAP-ML/Tree-GRPO and a separately configured retrieval service. Preserve the
  upstream rollout counts until the paper's 16-path configuration is established.

- The upstream tree example references an undefined learning rate. Agent used the upstream YAML
  default of 1e-6 and retained the original warmup and step numbering. Evaluation accepts test
  or dev examples only. See [Tree-GRPO evaluation](../knowledge/evaluation.md#tree-grpo).

## History

### 2026-12-21 — CPU checks

Imported 201 upstream paths with five documented file changes. Checked the training and evaluation
configurations without Ray workers. Synthetic HotpotQA records passed through Parquet preparation
and the fork's loader. All five tests passed, including test versus dev selection and rejection of
training-only data during evaluation. Imported the optional retrieval server without loading an
index or starting the service. No training or GPU inference ran.

### 2026-12-21 — Upstream identification

Official clone at `19bf3fa0c74d8b9ba70619a09a2fd480c31b9d59`. Its multi-hop example uses two
trees with three selected paths per tree. Table 6 of the repository paper specifies 16 paths.
