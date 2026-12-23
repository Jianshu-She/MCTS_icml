"""Replay online_tree on TreeRL training traces (two split sites, two children each).

Run from the repository root after training with SAVE_BRANCH_TRACES=1:
    python methods/treerl/inference/calibrate_threshold.py outputs/treerl/seed45_tree/calibration

The target is the first maximum-surprisal eligible token, including the final
token. Online decoding cannot branch on the final token. A missed fork counts
as a miss. This measures split agreement, not answer accuracy or latency.
"""

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median


@dataclass
class Root:
    top: list[int]
    maxima: list[tuple[float, int]]

    def first_crossing(self, threshold):
        return next((i for score, i in self.maxima if score > threshold), None)


def parse_root(tree):
    lp, mask, nodes = tree["root_logprobs"], tree["root_mask"], tree["nodes"]
    if not nodes or len(lp) != len(mask) or len(lp) != nodes[0]["length"] or not all(map(math.isfinite, lp)):
        raise ValueError("Invalid root scores or lengths")
    eligible = [i for i, masked in enumerate(mask) if not masked]
    # Match TreeNode.get_max_entropy_tokens, including stable ties and a repeated singleton.
    top = sorted(eligible, key=lp.__getitem__)[:2]
    if len(top) == 1:
        top *= 2
    if any(n["parent"] != 0 for n in nodes[1:]) or Counter(n["split"] for n in nodes[1:]) != Counter(top * 2):
        raise ValueError("Saved branches disagree with retrospective top two (N=2, L=1, T=2)")

    # Only strict running maxima can be the first crossing of a nonnegative threshold.
    maxima = []
    for i in eligible:
        if i < len(lp) - 1 and -lp[i] > (maxima[-1][0] if maxima else 0.0):
            maxima.append((-lp[i], i))
    return Root(top, maxima)


def fit(roots):
    """Find the smallest threshold maximizing exact top-one matches."""
    delta = Counter()
    for root in roots:
        peaks = root.maxima
        if peaks and peaks[-1][1] == root.top[0]:
            # A match requires previous max <= threshold < top score.
            delta[peaks[-2][0] if len(peaks) > 1 else 0.0] += 1
            delta[peaks[-1][0]] -= 1
    threshold = 0.0
    active = best = 0
    for score in sorted(delta):
        active += delta[score]
        if active > best:
            best, threshold = active, score
    return threshold


def replay(roots, threshold):
    for root in roots:
        split = root.first_crossing(threshold)
        yield (split, split in root.top[:1], split in root.top)


def metrics(outcomes):
    splits = [i for i, _, _ in outcomes if i is not None]
    count = len(outcomes)
    hits = sum(hit for _, hit, _ in outcomes)
    return {
        "roots": count,
        "matches": hits,
        "match_rate": hits / count,
        "top2_rate": sum(hit for _, _, hit in outcomes) / count,
        "trigger_rate": len(splits) / count,
        "expected_paths": 2 + 4 * len(splits) / count,
        "median_split_index": median(splits) if splits else None,
    }


def evaluate(roots, threshold):
    return {"threshold": threshold, **metrics(list(replay(roots, threshold)))}


def calibrate(directory, window=10, baseline=2.3):
    if window <= 0 or not math.isfinite(baseline) or baseline < 0:
        raise ValueError("Expected a positive window and a finite nonnegative baseline")
    steps = defaultdict(list)
    counts = Counter()
    settings = set()
    seen = set()
    for path in sorted(directory.glob("rank-*.jsonl")):
        with path.open() as stream:
            for number, line in enumerate(stream, 1):
                try:
                    row = json.loads(line)
                    step = row["policy_step"]
                    key = (step, row["prompt_id"])
                    if key in seen:
                        raise ValueError("Repeated prompt at the same policy step")
                    seen.add(key)
                    settings.add((row["temperature"], row["top_p"], row["cap"]))
                    for tree in row["trees"]:
                        root = parse_root(tree)
                        steps[step].append(root)
                        counts["root_tokens"] += len(tree["root_logprobs"])
                        counts["paths"] += len(tree["nodes"])
                        counts["fork_choices"] += len(root.top)
                except (ValueError, KeyError, TypeError) as exc:
                    raise ValueError(f"{path}:{number}: {exc}") from exc
    if not steps or len(settings) != 1:
        raise ValueError("Expected rank-*.jsonl traces with one set of sampling parameters")

    # policy_step is the number of updates BEFORE sampling the recorded roots.
    blocks = defaultdict(list)
    for step in sorted(steps):
        blocks[step // window].append(step)
    history, windows = [], []
    forward = defaultdict(list)
    for block_steps in blocks.values():
        roots = [root for step in block_steps for root in steps[step]]
        if windows:
            # Score this block using only thresholds available before its first update.
            rules = {
                "baseline": baseline,
                "frozen": windows[0]["window_fit"]["threshold"],
                "rolling": windows[-1]["window_fit"]["threshold"],
                "expanding": windows[-1]["cumulative_fit"]["threshold"],
            }
            for name, threshold in rules.items():
                forward[name].extend(replay(roots, threshold))
        history.extend(roots)
        windows.append(
            {
                "first_update": block_steps[0] + 1,
                "last_update": block_steps[-1] + 1,
                "window_fit": evaluate(roots, fit(roots)),
                "cumulative_fit": evaluate(history, fit(history)),
                "baseline": evaluate(roots, baseline),
            }
        )
    return {
        "prompt_records": len(seen),
        **counts,
        "windows": windows,
        "forward": {name: metrics(results) for name, results in forward.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path, help="Run's calibration directory")
    parser.add_argument("--window", type=int, default=10, help="Optimizer updates per block (default 10)")
    parser.add_argument("--baseline", type=float, default=2.3, help="Fixed surprisal threshold in nats (default 2.3)")
    args = parser.parse_args()
    print(json.dumps(calibrate(args.directory, args.window, args.baseline), indent=2))
