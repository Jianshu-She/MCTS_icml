"""Strict regrade of evaluate_m7.py predictions (the "strict" grader; the "stored" grader is the evaluator's own
openrlhf/utils/math_verifier, recorded in predictions.jsonl).

Per row: fs = stored greedy correct; fr = greedy answer equal to gold under the reference check (math_verify on
\\boxed{}-wrapped strings, or equal after norm()); fx = flat_strict = fr, but a length-truncated greedy response
without a complete \\boxed{} gets no credit; ts = stored Tree30 correct; tr = stored Tree30 winner under the reference
check; tv = tree_revote: the 30 candidate answers re-clustered with the reference equivalence (None when the top tie
mixes gold and non-gold clusters); tvr = tv, or tr when tv is None.
The "strict" grader in the results is (fx, tvr). CPU only; needs `pip install math-verify`.
  python3 strict_grader.py <predictions.jsonl> <out.json>
"""

import functools
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root (openrlhf/)
from math_verify import parse, verify  # noqa: E402

from openrlhf.utils import math_verifier as mv  # noqa: E402

OUT = Path("grades")  # callers set OUT before job()


def _strip_text(s: str) -> str:
    for _ in range(3):
        s = re.sub(r"\\(?:text|textbf|mathrm|mbox|mathbf)\s*\{([^{}]*)\}", r"\1", s)
    return s


def norm(s: str) -> str:
    s = s or ""
    s = s.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    s = _strip_text(s)
    for a, b in [
        ("\\dfrac", "\\frac"),
        ("\\tfrac", "\\frac"),
        ("\\left", ""),
        ("\\right", ""),
        ("\\!", ""),
        ("\\,", ""),
        ("\\;", ""),
        ("\\:", ""),
        ("\\ ", ""),
        ("^\\circ", ""),
        ("^{\\circ}", ""),
        ("\\circ", ""),
        ("\\%", ""),
        ("%", ""),
        ("\\$", ""),
        ("$", ""),
        ("−", "-"),
        ("π", "\\pi"),
        ("\\displaystyle", ""),
    ]:
        s = s.replace(a, b)
    s = re.sub(r"\s+", "", s).lower().strip(".")
    s = re.sub(r"^[a-z]\s*=", "", s)  # leading 'x='
    return s


_pc = {}


def bparse(s):
    s = (s or "").replace("<|im_end|>", "").replace("<|endoftext|>", "")
    if s not in _pc:
        try:
            _pc[s] = parse("\\boxed{" + s + "}", parsing_timeout=2) if s.strip() else []
        except Exception:
            _pc[s] = []
    return _pc[s]


@functools.lru_cache(maxsize=None)
def ref_equiv(pred, gold):
    if not pred:
        return False
    if norm(pred) == norm(gold):
        return True
    g, p = bparse(gold), bparse(pred)
    if g and p:
        try:
            return bool(verify(g, p, timeout_seconds=2))
        except Exception:
            return False
    return False


def revote(cands, gold):
    clusters = []
    for c in cands:
        if not c:
            continue
        for cl in clusters:
            if ref_equiv(c, cl[0]):
                cl.append(c)
                break
        else:
            clusters.append([c])
    if not clusters:
        return False
    top = max(len(c) for c in clusters)
    winners = [c for c in clusters if len(c) == top]
    oks = [ref_equiv(c[0], gold) for c in winners]
    if len(winners) > 1 and any(oks) and not all(oks):
        return None
    return oks[0]


def job(args):
    seed, method, setname, step, path = args
    out = OUT / f"{seed}_{method}_{setname}_{step:03d}.json"
    if out.exists():
        return str(out)
    rows = [json.loads(l) for l in open(path)]
    res = []
    for r in rows:
        f, t, g = r["flat"], r["tree"], r["gold"]
        fref = ref_equiv(f["answer"], g)
        trunc = f["finish_reason"] == "length"
        box = bool(mv._last_balanced_box(f["response"]))
        tref = ref_equiv(t["answer"], g)
        rv = revote(t.get("candidate_answers", []), g)
        res.append(
            {
                "id": r["id"],
                "fs": bool(f["correct"]),
                "fr": fref,
                "fx": fref and not (trunc and not box),
                "trunc": trunc,
                "ts": bool(t["correct"]),
                "tr": tref,
                "tv": rv,
                "tvr": tref if rv is None else rv,
            }
        )
    json.dump(
        {"seed": seed, "method": method, "set": setname, "step": step, "path": str(path), "rows": res}, open(out, "w")
    )
    return str(out)


if __name__ == "__main__":
    sys.setrecursionlimit(10000)
    OUT = Path(sys.argv[2]).parent
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = Path(job(("x", "x", "x", 0, sys.argv[1])))
    tmp.replace(sys.argv[2])
    rows = json.load(open(sys.argv[2]))["rows"]
    n = len(rows)
    print(
        f"n {n}  greedy stored {sum(r['fs'] for r in rows)} strict {sum(r['fx'] for r in rows)}  "
        f"Tree30 stored {sum(r['ts'] for r in rows)} strict {sum(bool(r['tvr']) for r in rows)}"
    )
