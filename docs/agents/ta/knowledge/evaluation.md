# Evaluation procedures

Run commands from the repository root. See [1.5B and 7B results](results.md) for measured scores and job IDs.

- **README reproduction** — `methods/treerl/inference/evaluate_checkpoint.py:431` evaluates each checkpoint with greedy decoding and Tree30. Tree30 uses six roots, two split positions per root and two branches per split. See the [run record](../work/readme-1.5b.md).
- **Voting** — `methods/treerl/inference/evaluate_checkpoint.py:78` groups equivalent answers and uses mean log probability to break ties. `methods/treerl/openrlhf/utils/math_verifier.py:94` checks equivalence.
- **Latency** — `methods/treerl/inference/latency.py:112` selects the procedure. Tree6 uses two roots with two extra branches per root. IID6 draws six independent samples. The [protocol](../../../../methods/treerl/inference/LATENCY.md) describes timing and hardware.
- **Metrics** — `methods/treerl/inference/latency_report.py:12` divides correct on-time answers by all questions. The optional bootstrap at `methods/treerl/inference/latency_report.py:27` resamples six answers with replacement. Deadline scores use the original vote.

## MATH-4.5K

Local file `datasets/eval/minimal_math4500.jsonl` comes from the
[pinned MATH test split](https://huggingface.co/datasets/DigitalLearningGmbH/MATH-lighteval/blob/0530c78699ea5e8eb5530600900e1f328b48acad/data/test-00000-of-00001.parquet).
Exclude all 500 exact MATH500 question matches from 5,000 distinct problems, keeping source order.
Use the last balanced boxed answer from each solution (verified against all 500 validation labels).
IDs use `math-test/sha256/` plus the hash of the UTF-8 question. Local source and one-based overlap
line numbers are in `outputs/math4500/test.parquet` and `outputs/math4500/overlap.tsv`.
The split has 123 exact matches to the local training file. See the [backlog](../TODO.md).
