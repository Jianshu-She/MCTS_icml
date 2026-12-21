"""Score a TreePO generation Parquet file without launching Ray or a model."""

import argparse
import json
from functools import partial
from pathlib import Path
from statistics import mean

import pandas as pd
from verl.trainer.ppo.metric_utils import bootstrap_metric, calc_maj_val
from verl.utils.reward_score import default_compute_score


def score_row(source, responses, gold, k):
    if len(responses) != k:
        raise ValueError(f"Expected {k} paths per prompt, got {len(responses)}")
    scores = [default_compute_score(source, text, gold) for text in responses]
    # Mirror main_eval.py's major_v2. Group by the extracted answer without consulting gold.
    votes = [{"pred": s["extra_info"]["pred"], "val": int(s["score"] > 0)} for s in scores]
    result = {"mean": mean(v["val"] for v in votes)}
    if k > 1:
        reducer = partial(calc_maj_val, vote_key="pred", val_key="val")
        [(majority, _)] = bootstrap_metric(votes, subset_size=k, reduce_fns=[reducer], n_bootstrap=1000, seed=42)
        result["maj"] = float(majority)
    return result


def score(path, k):
    data = pd.read_parquet(path)
    if data.empty:
        raise ValueError("Empty evaluation set")
    rows = []
    for i, row in enumerate(data.itertuples(index=False)):
        metrics = score_row(row.data_source, row.responses, row.reward_model["ground_truth"], k)
        rows.append({"id": str(getattr(row, "uuid", i)), "source": row.data_source, **metrics})
    summary = {}
    for source in sorted({row["source"] for row in rows}):
        subset = [r for r in rows if r["source"] == source]
        scores = {f"{m}@{k}": mean(r[m] for r in subset) for m in ("mean", "maj") if m in subset[0]}
        summary[source] = {"questions": len(subset), **scores}
    with path.with_name("scores.jsonl").open("w") as out:
        for row in rows:
            print(json.dumps(row), file=out)
    path.with_name("summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("k", type=int, choices=(1, 6, 16))
    args = parser.parse_args()
    print(json.dumps(score(args.path, args.k), indent=2))
