#!/usr/bin/env python3
"""Pre-registered "convincing" check for confirmed 7B mismatch pairs (written 2026-12-15 before any ext result).
Works on a variant root R (same layout as screen.py).

Pair (b, a): b = the candidate (later checkpoint, or the tree arm), a = the reference (earlier / base, or the chain arm),
i.e. screen.py's (x, y). It must be CONFIRMED by the section-10 rule, recomputed here from the graded evaluations:
  screen on MATH500 (stored OR strict): within-run greedy diff <= -5 AND Tree30 diff >= +3; tree-vs-chain (same seed,
  same update) greedy diff <= -6 AND Tree30 diff >= -2; confirm on heldout500 (BOTH graders): greedy diff <= -3 AND
  Tree30 diff >= -2.
A confirmed pair is CONVINCING iff on math_heldout_ext (data/math_heldout_ext.jsonl, 1,704 problems), under BOTH graders
(stored; strict_revote = flat_strict / tree_revote of grading/strict_grader.py job()):
  greedy(b) - greedy(a) < 0 with one-sided exact McNemar p < 0.05 (binomial on the discordant items:
  p = P[X >= n_a_only], X ~ Bin(n_a_only + n_b_only, 1/2)), AND Tree30(b) - Tree30(a) >= 0.
Reported as well (no decision): MATH500, heldout500, ext and pooled heldout500+ext, each with counts, diffs, discordant
counts, McNemar p (greedy one-sided b<a; Tree30 one-sided b>a and two-sided) under both graders.
Status: convincing | not_convincing | pending_ext (an ext eval is missing) | not_confirmed (section 10 not met or a
MATH500/heldout500 eval missing; the ext rule does not apply, numbers are still reported when present).

Pairs: --pair X@S:Y@S (run@step, run = base | seed<S>_<tree|chain>; base step 0), repeatable; default = every pair with
status "confirmed" in R/screen/screen_*.json (union).
Evals: R/base/<d>/chain/step_000 and R/<run>/<d>/<method>/step_<SSS>, d = eval (MATH500), eval_confirm (heldout500),
eval_ext (ext). Grades are cached in R/grades with screen.py's names (content-addressed). An ext eval must have
summary data_sha256 = the pinned ext sha (data/SHA256SUMS) and prediction ids = the ext unique_ids in order.
Sampler tie (refused otherwise): each member's ext summary equals its own heldout500 summary, and a's ext summary equals
b's, on tree_temperature, top_p, min_p, flat_answer_decode_token_cap, tree_parameters, seed, shadow_charge_skipped.

Usage (CPU; grader imports need the runtime env):
  CUDA_VISIBLE_DEVICES= python3 convince.py --root R [--pair ...]
      report: stdout + R/convince/convince_<ts>.json
  ... convince.py --root R --pending   stdout: only the ext evaluations still needed for confirmed pairs, one per line:
      <model_dir> <outdir>   (run: eval/eval-7b.sh <variant> <model_dir> ext <run_dir> <method> <step>)
"""

import argparse
import glob
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
from math import comb
from pathlib import Path

B = Path(__file__).resolve().parents[1]  # qwen7b/ (data/, grading/)
_spec = importlib.util.spec_from_file_location("ra", B / "grading" / "strict_grader.py")
ra = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ra)

SETS = {"math500": "eval", "heldout500": "eval_confirm", "heldout_ext": "eval_ext"}
WITHIN, TVC, CONFIRM = (-5, 3), (-6, -2), (-3, -2)  # = screen.py
ALPHA = 0.05
GRADERS = {"stored": ("fs", "ts"), "strict_revote": ("fx", "tvr")}  # per-row keys (greedy, Tree30) in ra.job rows
BASE = ("base", 0)
SAMPLER_KEYS = (
    "tree_temperature",
    "top_p",
    "min_p",
    "flat_answer_decode_token_cap",
    "tree_parameters",
    "seed",
    "shadow_charge_skipped",
)  # must agree: ext vs heldout500 of each member, and ext of b vs ext of a
R = B


def log(*a, pending=False):
    print(*a, file=sys.stderr if pending else sys.stdout, flush=True)


def sha_file(path, n=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:n] if n else h.hexdigest()


def method_of(run):
    return "chain" if run == "base" else re.fullmatch(r"seed\d+_(tree|chain)", run).group(1)


def evaldir(node, setname):
    run, step = node
    if node == BASE:
        return R / "base" / SETS[setname] / "chain" / "step_000"
    return R / run / SETS[setname] / method_of(run) / f"step_{step:03d}"


def has_eval(node, setname):
    d = evaldir(node, setname)
    return (d / "summary.json").exists() and (d / "predictions.jsonl").exists()


def gradejob(tag, setname, step, path):
    """= screen.gradejob: cache R/grades/<tag>_x_<set>_<step>.json, tag = <base|run>-<sha12(predictions)>."""
    final = R / "grades" / f"{tag}_x_{setname}_{step:03d}.json"
    if final.exists():
        return final
    tmp = R / "grades" / f".tmp_{os.getpid()}"
    tmp.mkdir(parents=True, exist_ok=True)
    ra.OUT = tmp
    out = Path(ra.job((tag, "x", setname, step, path)))
    os.replace(out, final)
    try:
        tmp.rmdir()
    except OSError:
        pass
    return final


def rows(node, setname, cache, ext_ids=None, ext_sha=None):
    """Graded rows [{id, fs, fx, ts, tvr, ...}] or None if the eval is missing."""
    key = (node, setname)
    if key not in cache:
        if not has_eval(node, setname):
            cache[key] = None
        else:
            d = evaldir(node, setname)
            if setname == "heldout_ext":
                s = json.loads((d / "summary.json").read_text())
                if s.get("data_sha256") != ext_sha:
                    raise SystemExit(f"{d}: summary data_sha256 {s.get('data_sha256')} != pinned ext sha {ext_sha}")
            tag = f"{'base' if node == BASE else node[0]}-{sha_file(d / 'predictions.jsonl', 12)}"
            rr = json.load(open(gradejob(tag, setname, node[1], d / "predictions.jsonl")))["rows"]
            if setname == "heldout_ext" and [r["id"] for r in rr] != ext_ids:
                raise SystemExit(f"{d}: prediction ids differ from the ext unique_ids")
            cache[key] = rr
    return cache[key]


def sampler_of(node, setname):
    d = evaldir(node, setname)
    s = json.loads((d / "summary.json").read_text())
    missing = [k for k in SAMPLER_KEYS if k not in s]
    if missing:
        raise SystemExit(f"{d}/summary.json lacks sampler fields {missing}")
    return {k: s[k] for k in SAMPLER_KEYS}


def check_sampler(x, y):
    """Ext evals use the sampler of the pair's own bundle. Refuse if a member's ext summary differs from its own
    heldout500 summary, or a's ext summary from b's, on any SAMPLER_KEYS field."""
    ext = {}
    for n in (x, y):
        if not has_eval(n, "heldout_ext"):
            continue
        ext[n] = sampler_of(n, "heldout_ext")
        if has_eval(n, "heldout500"):
            h = sampler_of(n, "heldout500")
            bad = {k: (ext[n][k], h[k]) for k in SAMPLER_KEYS if ext[n][k] != h[k]}
            if bad:
                raise SystemExit(
                    f"{n[0]}@{n[1]}: ext summary differs from its heldout500 summary on {bad} "
                    f"(ext, heldout500); the ext eval did not use the bundle's sampler"
                )
    if len(ext) == 2:
        bad = {k: (ext[x][k], ext[y][k]) for k in SAMPLER_KEYS if ext[x][k] != ext[y][k]}
        if bad:
            raise SystemExit(f"pair {x} vs {y}: ext summaries differ on {bad} (b, a)")
        ns = [
            len(json.loads((evaldir(n, "heldout_ext") / "summary.json").read_text()).get("shards") or [None])
            for n in (x, y)
        ]
        if ns[0] != ns[1]:  # same shard layout for both members
            raise SystemExit(f"pair {x} vs {y}: ext evals use {ns[0]} vs {ns[1]} shards (b, a)")


def p_upper(k, n):
    """P[X >= k], X ~ Bin(n, 1/2) (exact)."""
    return 1.0 if n == 0 else sum(comb(n, i) for i in range(k, n + 1)) / 2**n


def compare(rb, ra_):
    """b vs a on the same items (ids must match in order)."""
    if [r["id"] for r in rb] != [r["id"] for r in ra_]:
        raise SystemExit("pair members were evaluated on different items")
    out = {"n": len(rb)}
    for g, (gk, tk) in GRADERS.items():
        d = {}
        for name, k in (("greedy", gk), ("tree30", tk)):
            xb, xa = [bool(r[k]) for r in rb], [bool(r[k]) for r in ra_]
            a_only = sum(a and not b for a, b in zip(xa, xb))
            b_only = sum(b and not a for a, b in zip(xa, xb))
            nd = a_only + b_only
            lo, hi = p_upper(a_only, nd), p_upper(b_only, nd)
            d[name] = {
                "a": sum(xa),
                "b": sum(xb),
                "diff": sum(xb) - sum(xa),
                "a_only": a_only,
                "b_only": b_only,
                "p_one_sided_b_lt_a": lo,
                "p_one_sided_b_gt_a": hi,
                "p_two_sided": min(1.0, 2 * min(lo, hi)),
            }
        out[g] = d
    return out


def kind_of(x, y):
    if y == BASE or x[0] == y[0]:
        return "within"
    sx, sy = re.fullmatch(r"seed(\d+)_(tree|chain)", x[0]), re.fullmatch(r"seed(\d+)_(tree|chain)", y[0])
    if sx and sy and sx.group(1) == sy.group(1) and (sx.group(2), sy.group(2)) == ("tree", "chain") and x[1] == y[1]:
        return "tree_vs_chain"
    raise SystemExit(f"pair {x} vs {y} is neither within-run nor same-seed same-update tree-vs-chain")


def node_of(s):
    run, step = s.split("@")
    node = (run, int(step))
    if run == "base" and node != BASE:
        raise SystemExit("base is base@0")
    if run != "base" and not re.fullmatch(r"seed\d+_(tree|chain)", run):
        raise SystemExit(f"bad run {run}")
    return node


def screen_pairs():
    pairs = []
    for f in sorted(glob.glob(str(R / "screen" / "screen_*.json"))):
        for r in json.load(open(f)).get("report", []):
            if r.get("status") == "confirmed":
                pairs.append((tuple(r["x"]), tuple(r["y"])))
    return list(dict.fromkeys((tuple(x), tuple(y)) for x, y in pairs))


def main():
    global R
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="variant root (e.g. outputs/lr5)")
    ap.add_argument("--pair", action="append", default=[], help="X@S:Y@S, b = X (candidate), a = Y (reference)")
    ap.add_argument("--pending", action="store_true")
    ap.add_argument("--ext-data", default=None, help="default: qwen7b/data/math_heldout_ext.jsonl")
    ap.add_argument("--ext-sha256", default=None, help="default: the pinned sha in data/SHA256SUMS (tests only)")
    a = ap.parse_args()
    R = Path(a.root).resolve()
    ext_data = Path(a.ext_data) if a.ext_data else B / "data/math_heldout_ext.jsonl"
    pinned = a.ext_sha256 or next(
        ln.split()[0] for ln in open(B / "data/SHA256SUMS") if ln.split()[1:] == ["math_heldout_ext.jsonl"]
    )
    ext_sha = sha_file(ext_data)
    if ext_sha != pinned:
        raise SystemExit(f"{ext_data} sha256 {ext_sha} != pinned {pinned}")
    ext_ids = [json.loads(x)["unique_id"] for x in open(ext_data, encoding="utf-8") if x.strip()]
    (R / "grades").mkdir(parents=True, exist_ok=True)

    pairs = [tuple(node_of(s) for s in p.split(":")) for p in a.pair] if a.pair else screen_pairs()
    cache, report, need = {}, [], []
    for x, y in pairs:
        kind = kind_of(x, y)
        check_sampler(x, y)
        e = {"kind": kind, "b": list(x), "a": list(y)}
        res = {s: (rows(x, s, cache, ext_ids, ext_sha), rows(y, s, cache, ext_ids, ext_sha)) for s in SETS}
        sets = {s: compare(rb, ra_) for s, (rb, ra_) in res.items() if rb is not None and ra_ is not None}
        if "heldout500" in sets and "heldout_ext" in sets:
            hb, ha = res["heldout500"]
            eb, ea = res["heldout_ext"]
            if set(r["id"] for r in hb) & set(ext_ids):
                raise SystemExit("heldout500 and ext share ids")
            sets["pooled_heldout500_ext"] = compare(hb + eb, ha + ea)
        e["sets"] = sets
        # section 10, recomputed
        conf = None
        if "math500" in sets and "heldout500" in sets:
            gmin, vmin = WITHIN if kind == "within" else TVC
            m = sets["math500"]
            h = sets["heldout500"]
            screen = {g: m[g]["greedy"]["diff"] <= gmin and m[g]["tree30"]["diff"] >= vmin for g in GRADERS}
            cpass = {g: h[g]["greedy"]["diff"] <= CONFIRM[0] and h[g]["tree30"]["diff"] >= CONFIRM[1] for g in GRADERS}
            conf = any(screen.values()) and all(cpass.values())
            e["section10"] = {"screen_pass": screen, "confirm_pass": cpass, "confirmed": conf}
        if not conf:
            e["status"] = "not_confirmed"
        elif "heldout_ext" not in sets:
            e["status"] = "pending_ext"
            for n in (x, y):
                if not has_eval(n, "heldout_ext"):
                    need.append(n)
        else:
            x_ = sets["heldout_ext"]
            crit = {
                g: {
                    "greedy_diff_lt_0": x_[g]["greedy"]["diff"] < 0,
                    "greedy_mcnemar_p_lt_0.05": x_[g]["greedy"]["p_one_sided_b_lt_a"] < ALPHA,
                    "tree30_diff_ge_0": x_[g]["tree30"]["diff"] >= 0,
                }
                for g in GRADERS
            }
            e["convincing_criteria"] = crit
            e["status"] = "convincing" if all(all(c.values()) for c in crit.values()) else "not_convincing"
        report.append(e)

    def model_of(n):
        if n == BASE:
            return json.loads((R / "gate" / "sampler_final.json").read_text())["model"]
        return str(R / n[0] / "ckpt" / f"_actor_global_step{n[1]}")

    lines = []
    for n in dict.fromkeys(need):
        out = R / ("base" if n == BASE else n[0]) / "eval_ext"
        lines.append(f"{model_of(n)} {out}")
    if a.pending:
        for ln in lines:
            print(ln, flush=True)
        return

    for e in report:
        log(f"{e['status']:15} {e['kind']:13} b={e['b'][0]}@{e['b'][1]} a={e['a'][0]}@{e['a'][1]}")
        for s, d in e["sets"].items():
            parts = []
            for g in GRADERS:
                gr, tr = d[g]["greedy"], d[g]["tree30"]
                parts.append(
                    f"{g}: greedy {gr['b']}-{gr['a']}={gr['diff']:+d} (disc {gr['a_only']}/{gr['b_only']}, "
                    f"p1={gr['p_one_sided_b_lt_a']:.4f}) Tree30 {tr['b']}-{tr['a']}={tr['diff']:+d} "
                    f"(p2={tr['p_two_sided']:.4f})"
                )
            log(f"    {s:22} n={d['n']:4d}  " + " | ".join(parts))
        if "convincing_criteria" in e:
            log(f"    ext criteria: {e['convincing_criteria']}")
    tally = {}
    for e in report:
        tally[e["status"]] = tally.get(e["status"], 0) + 1
    log("TALLY:", json.dumps(tally))
    log("PENDING ext evals:", lines)
    od = R / "convince"
    od.mkdir(exist_ok=True)
    f = od / f"convince_{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}.json"
    json.dump(
        {
            "root": str(R),
            "rule": {
                "section10": {"within": WITHIN, "tree_vs_chain": TVC, "confirm_both": CONFIRM},
                "convincing": "ext, both graders: greedy diff < 0 and one-sided exact McNemar "
                "p < 0.05, and Tree30 diff >= 0",
                "alpha": ALPHA,
            },
            "ext_data": str(ext_data),
            "ext_sha256": ext_sha,
            "ext_n": len(ext_ids),
            "report": report,
            "tally": tally,
            "pending": lines,
        },
        open(f, "w"),
        indent=1,
    )
    log(f"report {f}")


if __name__ == "__main__":
    sys.setrecursionlimit(10000)
    main()
