# Conference response on tree RL validation and deployment

**External source** — The user supplied both parts of the authors’ general response on 2026-12-17.
The text below preserves the authors’ wording and figures with Markdown formatting adjusted.
Tables A and B describe the response’s 7B TreeRL study on MATH500. The submitted paper’s
7B TreePO deployment study used MATH-4.5K. See [local results](results.md) and
[open reproduction questions](../TODO.md) for our own work.

[Table A](#table-a) · [Table B](#table-b)

---

## General Response -- part 1

We sincerely thank all three reviewers for their careful reading and constructive feedback. Two concerns are shared across the reviews, and we address them here before the individual responses: whether our finding is expected (Reviewer iWNb), and whether tree inference is worth deploying once latency is counted (Reviewers qojX and iWNb).

### Concern 1: Isn't it expected that a policy does best under the procedure it was trained with?

We understand why the finding can seem expected: once stated, the intuition is natural, and we agree with it. Our point is that, although expected in principle, it has not shaped how tree RL is evaluated, and its consequences had not been measured.

- *Current practice does not reflect it.* All five tree-RL methods we surveyed train by branching but validate without it (greedy, maj@16 or mean@16; Table 1), and their comparisons with standard RL are drawn under that procedure. To our knowledge, no prior work compares the two kinds of policy under both procedures (§2.2).
- *The size of the effect is not obvious from the intuition.* The intuition alone does not say whether the effect is a small correction or large enough to change conclusions. We find the latter: in all five comparisons, the tree-trained policy trails DAPO under standard validation and leads under tree validation, with a 5.4 ± 0.7-point shift on average (Table 2). It also changes which checkpoint is selected and whether training appears to help at all (§4.3, Figure 1).
- *It is not simply that the tree sampler is stronger.* Both procedures use the same budget and scoring. A stronger sampler would lift both policies equally; instead, each procedure favors the policy trained with it, in every comparison and at 22 of 25 checkpoints (§4.4).

These results matter because validation is used to compare RL methods, monitor training progress, and select checkpoints. If the validation procedure changes these decisions, it cannot be treated as a minor implementation detail. We therefore believe that tree RL should be evaluated under both standard and tree validation, with the evaluation procedure clearly reported. We will make this motivation more explicit in the revision.

### Concern 2: Is tree inference worth deploying once latency is counted?

We agree with Reviewers qojX and iWNb that token savings alone do not establish the practical value of tree inference. We have therefore measured end-to-end latency and accuracy under different response-time limits. These results help answer a practical question raised by our findings: when is the accuracy gain from tree inference worth its latency cost?

In addition, for this response we explored a new tree inference procedure, which is not part of the submitted paper: a non-batch tree that branches dynamically during decoding, without constructing a full tree. It tests whether tree inference can be made as fast as standard decoding while keeping the accuracy gain of tree training. As we show below, our results point to a dilemma for tree RL.

**Setup.** One H200 per run; vLLM with CUDA graphs and prefix caching; MATH500; a 7B tree-trained policy (Qwen2.5-7B, TreeRL) compared with a DAPO-trained policy. Each procedure starts from a cleared cache; latency is per question, end to end, including answer selection.

**Procedures.**

- *IID6*: 6 independent samples + majority vote.
- *Batch tree (Tree6)*: the training procedure with 6 paths. It generates the root responses in full, then forks at high-uncertainty tokens and generates the branches in a second round; majority vote.
- *Non-batch tree* (new in this response, not in the submitted paper): branches at run time. Each trajectory decodes normally until a token's negative log-probability exceeds a threshold calibrated to the training fork points; there it samples alternative continuations up to the next paragraph break, keeps the one with the highest mean log-probability, and continues. We run 1 trajectory, or 6 in one batch with majority vote. It uses the training fork rule but never builds a full tree, so no answer waits for a later round.

### Table A

**Latency and accuracy.**

| Procedure | Acc. (%) | Median latency (s) | Generated tokens / q |
| :--- | ---: | ---: | ---: |
| *Reference: the RL rollout procedure* | | | |
| Batch tree, identical to the training rollouts (EPTree M6 N2 T2, 30 paths) + vote | 80.7 | 72.6 | 68K |
| *Decoding procedures for deployment* | | | |
| Greedy decoding | 73.3 | 14.2 | 3.2K |
| DAPO + IID6 + vote | 74.7 | 23.1 | 14.2K |
| Tree RL + batch tree (Tree6) + vote | 78.3 | 30.5 | 12.6K |
| Tree RL + non-batch tree (1 trajectory) | 71.6 | 17.2 | 3.4K |
| Tree RL + non-batch tree (6 trajectories) + vote | 75.1 | 21.2 | 11.6K |

## General Response -- part 2

### Table B

**Accuracy under a per-question response-time limit** (correct and returned within the limit).

| Limit (s) | 15 | 30 | 45 | 60 | 90 | 120 | 180 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy decoding | 48.3 | 54.7 | 73.3 | 73.3 | 73.3 | 73.3 | 73.3 |
| DAPO + IID6 + vote | 17.5 | 55.3 | 70.4 | 74.7 | 74.7 | 74.7 | 74.7 |
| Tree RL + batch tree (Tree6) + vote | 15.2 | 43.1 | 66.0 | 71.7 | 78.3 | 78.3 | 78.3 |
| Tree RL + non-batch tree (1 trajectory) | 44.9 | 53.8 | 71.6 | 71.6 | 71.6 | 71.6 | 71.6 |
| Tree RL + non-batch tree (6 trajectories) + vote | 16.5 | 58.5 | 70.3 | 75.1 | 75.1 | 75.1 | 75.1 |
| *Reference: RL rollout procedure (batch tree, 30 paths)* | *0.0* | *5.0* | *20.0* | *40.0* | *63.3* | *78.3* | *80.7* |

**Findings.**

- *The batch tree is the most accurate but slow:* 78.3% at 30.5 s (2.1× greedy, 1.3× IID6). It is never the most accurate under limits of 60 s or less, and is from about 90 s on.
- *The non-batch tree removes the latency, but also most of the accuracy gain:* with 6 trajectories, it is faster than IID6 (21.2 s vs 23.1 s), but its accuracy (75.1%) is at the level of DAPO + IID6 (74.7%), 3.2 points below Tree6.
- *With a single trajectory, it is below greedy decoding:* 71.6% vs 73.3%, at a similar latency (17.2 s vs 14.2 s).

**A dilemma for tree RL.** Our results show that tree RL faces a dilemma:

- *Deployed with standard decoding,* it is fast, but it trails DAPO.
- *Deployed with batch tree inference,* it outperforms DAPO, but costs latency.
- *Deployed with dynamic branching (our non-batch tree),* it is fast again, but most of the accuracy gain is lost.

This dilemma is invisible when tree RL is validated only with standard decoding, which is why we believe our finding matters. It also leaves room for future work: how to design dynamic-branching tree inference that keeps the accuracy gain of tree training while saving latency. Much of this is a systems question, since current serving engines have no operation for forking a sequence during decoding. We will revise the manuscript to include these experiments in §4.6 and to state this dilemma clearly in the discussion.
