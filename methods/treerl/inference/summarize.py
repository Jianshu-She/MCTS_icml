"""Compare tree-trained and chain-trained checkpoints, per seed and update.

Reads <root>/seed<S>_<method>/<subdir>/<method>/step_<N>/summary.json (written by evaluate_checkpoint.py) or the flat
files in results/ of this repository, and prints for every seed/update:

  C-A : greedy (flat) accuracy, tree-trained minus chain-trained, in questions
  D-B : EPTree majority-vote accuracy, tree-trained minus chain-trained, in questions

Usage: python inference/summarize.py [root] [subdir]      (defaults: results/math500 in this repository)
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
root = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "math500"
sub = sys.argv[2] if len(sys.argv) > 2 else "eval"

cells = {}
for f in list(root.glob(f"seed*_*/{sub}/*/step_*/summary.json")) + list(root.glob("seed*_*_step*.json")):
    d = json.loads(f.read_text())
    seed = int(re.search(r"seed(\d+)_", str(f)).group(1))
    cells[(seed, d["method"], d["step"])] = (d["flat_correct"], d["tree_correct"], d["num_examples"])

print("seed step |  tree-trained   | chain-trained   |  C-A  D-B   (n)")
print("          | greedy treevote | greedy treevote |")
for seed in sorted({k[0] for k in cells}):
    diffs = []
    for step in sorted({k[2] for k in cells if k[0] == seed and k[2] > 0}):
        t, c = cells.get((seed, "tree", step)), cells.get((seed, "chain", step))
        if not t or not c:
            continue
        diffs.append(t[0] - c[0])
        print(
            f"{seed:4} {step:4} | {t[0]:6} {t[1]:8} | {c[0]:6} {c[1]:8} | {t[0] - c[0]:+4} {t[1] - c[1]:+4}   ({t[2]})"
        )
    if diffs:
        n = next(v[2] for k, v in cells.items() if k[0] == seed)
        print(
            f"{seed:4} mean C-A: {sum(diffs) / len(diffs):+.1f} questions = {100 * sum(diffs) / len(diffs) / n:+.2f} pp\n"
        )
