"""Convert the shared TreeRL prompts and labels to the verl Parquet schema."""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path)
args = parser.parse_args()
source = Path(__file__).resolve().parents[3] / "datasets/train/minimal_1600.jsonl"
rows = []
for i, line in enumerate(source.read_text().splitlines()):
    x = json.loads(line)
    if x.get("history") or not x["label"]:
        raise ValueError(f"Expected a single labelled prompt on line {i + 1}")
    rows.append(
        {
            "prompt": [{"role": "user", "content": x["text"]}],
            "data_source": x["data_type"],
            "reward_model": {"style": "rule", "ground_truth": x["label"]},
            "extra_info": {"index": i, "prompt_id": hashlib.sha256(x["text"].encode()).hexdigest()},
        }
    )
if not len({x["extra_info"]["prompt_id"] for x in rows}) == len(rows) == 1600:
    raise ValueError("Expected 1,600 distinct training prompts")
pq.write_table(pa.Table.from_pylist(rows), args.output)
assert pq.read_table(args.output).to_pylist() == rows
print("Round trip passed for 1,600 training records.")
