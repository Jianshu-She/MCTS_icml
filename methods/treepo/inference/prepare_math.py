"""Convert this repository's math evaluation JSONL files to TreePO chat Parquet."""

import argparse
import json
from pathlib import Path

import pandas as pd

SYSTEM = r"Please reason step by step, and put your final answer within \boxed{}."


def prepare(source, dest):
    records = []
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            records.append(
                {
                    "uuid": row["unique_id"],
                    "data_source": "MATH",
                    "prompt": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": row["Question"]},
                    ],
                    "reward_model": {"ground_truth": str(row["Answer"]), "style": "rule"},
                }
            )
    table = pd.DataFrame(records)
    if table.empty or table.uuid.isna().any() or not table.uuid.is_unique:
        raise ValueError("Expected nonempty math data with unique IDs")
    dest.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(dest, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.dest)
