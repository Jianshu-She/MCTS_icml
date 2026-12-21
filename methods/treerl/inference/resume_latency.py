"""Recover complete question records from an interrupted single-procedure run."""

import json


def load_completed(source, meta, rows):
    saved = json.loads((source / "config.json").read_text())
    if meta["procedures"] not in (["iid6"], ["tree6"], ["online_tree"]):
        raise ValueError("Resume requires one IID6, Tree6 or online_tree procedure")
    for key, value in meta.items():
        if key not in {"out", "resume_from"} and saved.get(key) != value:
            raise ValueError(f"Cannot resume with changed {key}")
    proc = meta["procedures"][0]
    completed = []
    with (source / f"{proc}.jsonl").open("rb") as stream:
        for i, line in enumerate(stream):
            if not line.endswith(b"\n"):
                break  # A timeout can leave the final write incomplete.
            result = json.loads(line)
            if i >= len(rows) or result["question_id"] != rows[i].get("unique_id", i):
                raise ValueError(f"Unexpected question at row {i + 1}")
            expected = 6
            if proc == "online_tree":
                forks = result["forks"]
                if forks not in (0, 1, 2) or forks != sum(
                    s is not None for s in result["split_offsets"]
                ):
                    raise ValueError(f"Unexpected fork count at row {i + 1}")
                expected = 2 + 2 * forks
            if (
                result["generated_sequences"] != expected
                or len(result["candidate_answers"]) != expected
            ):
                raise ValueError(f"Incomplete vote at row {i + 1}")
            completed.append(result)
    return completed
