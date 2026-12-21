#!/usr/bin/env python3
"""Screen and confirm mismatch pairs of one 7B variant root (rules fixed before any result).

Root layout (written by eval.sh): <root>/seed<S>_<tree|chain>/{eval,eval_confirm}/<method>/step_<SSS>/ and
<root>/base/{eval,eval_confirm}/chain/step_000/. Graders: "stored" (the evaluator's math_verifier) and
"strict_revote" (grading/strict_grader.py job(): flat_strict, tree_revote).
Screen (MATH500, n = 500; a pair passes under the stored OR the strict grader):
  within-run (same arm and seed; later b vs earlier a; a may be base): greedy(b)-greedy(a) <= -5 and Tree30(b)-Tree30(a) >= +3
  tree-vs-chain (same seed, same update): greedy(tree)-greedy(chain) <= -6 and Tree30(tree)-Tree30(chain) >= -2
Confirm (MATH-heldout500, n = 500, BOTH graders, screen direction): greedy diff <= -3 and Tree30 diff >= -2.
A confirmed pair is a 7B mismatch instance (no significance test).
Every pair is reported: negative / pending (passes the screen, heldout500 evals missing) / confirmed / failed
(confirmation failed) / not_yet (a MATH500 eval is missing but can still come) / unscreenable (a member can never be
evaluated: its arm FAILED, its step is past a GUARD_STOP, or its checkpoint is gone without an eval).
FAILED arms (GUARD_FAIL.json or a FAILED marker in <run>/ or R/locks/item_<S>_<m>/) are engineering failures: not
screened. A GUARD_STOP arm is screened up to its stop step s (s_reached if the training ended before s was saved).

Usage (CPU only; grader imports need the runtime env):
  CUDA_VISIBLE_DEVICES= python3 screen.py --root R --updates N [--seeds 42 43] [--delete]
      report: stdout + R/screen/screen_<ts>.json. Without --delete nothing is deleted (dry run).
  ... screen.py --root R --pending          stdout: ONLY the evaluations still needed, one per line, heldout500 first:
      <set> <run> <method> <step> <model_dir> <output_dir> <data_file>
      set = heldout500|math500; run = base|seed<S>_<tree|chain>; base -> method chain, step 0, model = the "model" of
      R/gate/sampler_final.json (else $BASE_MODEL), output_dir R/base/eval|eval_confirm. The evaluator
      writes <output_dir>/<method>/step_<SSS>/summary.json. Base heldout500 is always listed until done.
  --delete removes model weights (ckpt/_actor_global_step<s>) only for a SETTLED seed: both arms have MATH500 evals
  for every expected save step (10..60, or 10..s / s_reached after a GUARD_STOP; none for a FAILED arm) and no pair of the seed is
  pending or not_yet. Checkpoints of confirmed pairs are kept. Evals, predictions and logs stay.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
import time
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

B = Path(__file__).resolve().parents[1]
M = Path(os.environ.get("BASE_MODEL", "Qwen2.5-7B-Instruct-mathsys"))  # base model (for --pending)
spec = importlib.util.spec_from_file_location("ra", B / "grading" / "strict_grader.py")
ra = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ra)

SAVE_STEPS, STOP_AFTER = 10, 100  # set by --updates (m7i / m7p 60, lr5 100)
SETS = {"math500": ("eval", "math500.jsonl"), "heldout500": ("eval_confirm", "math_heldout500.jsonl")}
BASE = ("base", 0)
WITHIN, TVC, CONFIRM = (-5, 3), (-6, -2), (-3, -2)
R = B  # set by configure() (--root, for tests)
GRADES = B / "grades"
BASE_EVAL = {}


def configure(root: Path):
    global R, GRADES, BASE_EVAL
    R, GRADES = root, root / "grades"
    BASE_EVAL = {s: root / "base" / SETS[s][0] / "chain" / "step_000" for s in SETS}


def log(*a):
    print(*a, file=sys.stderr if PENDING_MODE else sys.stdout, flush=True)


PENDING_MODE = False


# --------------------------------------------------------------------------------------------- grading (cached)
def sha12(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:12]


def gradejob(job):
    """ra.job with a content-addressed cache name (a retrained run reuses paths, so the predictions' hash is part of
    the key) and an atomic write (several workers may call --pending at once)."""
    tag, setname, step, path = job
    name = f"{tag}_x_{setname}_{step:03d}.json"
    final = GRADES / name
    if final.exists():
        return str(final)
    tmpdir = GRADES / f".tmp_{os.getpid()}"
    tmpdir.mkdir(parents=True, exist_ok=True)
    ra.OUT = tmpdir
    out = Path(ra.job((tag, "x", setname, step, path)))
    os.replace(out, final)
    try:
        tmpdir.rmdir()
    except OSError:
        pass
    return str(final)


def grade_tag(node, d: Path) -> str:
    base = "base" if node == BASE else node[0]
    return f"{base}-{sha12(d / 'predictions.jsonl')}"


# --------------------------------------------------------------------------------------------- run layout
def method_of(run):
    return "chain" if run == "base" else re.fullmatch(r"seed\d+_(tree|chain)", run).group(1)


def seed_of(run):
    return int(re.match(r"seed(\d+)_", run).group(1))


def evaldir(node, setname):
    run, step = node
    if node == BASE:
        return BASE_EVAL[setname]
    return R / run / SETS[setname][0] / method_of(run) / f"step_{step:03d}"


def has_eval(node, setname):
    d = evaldir(node, setname)
    return (d / "summary.json").exists() and (d / "predictions.jsonl").exists()


def ckpt(node):
    return R / node[0] / "ckpt" / f"_actor_global_step{node[1]}"


def ckpt_ready(node):
    c = ckpt(node)
    return (c / "checkpoint_complete.json").exists() and (
        (c / "model.safetensors").exists() or (c / "model.safetensors.index.json").exists()
    )


def marker(run, name):
    S, m = seed_of(run), method_of(run)
    return (R / run / name).exists() or (R / "locks" / f"item_{S}_{m}" / name).exists()


def failed(run):
    return (R / run / "GUARD_FAIL.json").exists() or marker(run, "FAILED")


def guard_stop(run):
    """Last save step of a GUARD_STOP arm: s, or s_reached (0 if None) when the training ended before s was saved."""
    f = R / run / "GUARD_STOP.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    return (d["s_reached"] or 0) if "s_reached" in d else d["s"]


def done(run):
    return marker(run, "DONE") or guard_stop(run) is not None


def expected_steps(run):
    if failed(run):
        return []
    s = guard_stop(run)
    top = STOP_AFTER if s is None else min(s, STOP_AFTER)
    return list(range(SAVE_STEPS, top + 1, SAVE_STEPS))


def steps(run):
    out = set()
    for p in (R / run / "ckpt").glob("_actor_global_step*"):
        if (p / "checkpoint_complete.json").exists():
            out.add(int(p.name.rsplit("step", 1)[1]))
    for p in (R / run / "eval" / method_of(run)).glob("step_*"):
        if (p / "summary.json").exists():
            out.add(int(p.name.split("_")[1]))
    out.discard(0)
    s = guard_stop(run)
    return sorted(x for x in out if s is None or x <= s)


def member_state(node):
    """has_eval | can_come | impossible (for the MATH500 eval of a pair member)."""
    if has_eval(node, "math500"):
        return "has_eval"
    if node == BASE:
        return "can_come"
    run, s = node
    if not (R / run).exists():
        return "can_come"  # arm not started yet
    if failed(run):
        return "impossible"
    gs = guard_stop(run)
    if gs is not None and s > gs:
        return "impossible"
    if ckpt_ready(node):
        return "can_come"
    return "impossible" if done(run) else "can_come"


def counts(node, setname, cache):
    """{'stored': (greedy, vote), 'strict_revote': (greedy, vote)} or None if the eval is missing."""
    key = (node, setname)
    if key in cache:
        return cache[key]
    if not has_eval(node, setname):
        cache[key] = None
        return None
    d = evaldir(node, setname)
    f = gradejob((grade_tag(node, d), setname, node[1], d / "predictions.jsonl"))
    rows = json.load(open(f))["rows"]
    cache[key] = {
        "stored": (sum(r["fs"] for r in rows), sum(r["ts"] for r in rows)),
        "strict_revote": (sum(r["fx"] for r in rows), sum(bool(r["tvr"]) for r in rows)),
        "n": len(rows),
    }
    return cache[key]


# --------------------------------------------------------------------------------------------- main
def main():
    global PENDING_MODE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", help="default: every seed<S>_<m> dir in B")
    ap.add_argument("--delete", action="store_true")
    ap.add_argument("--pending", action="store_true")
    ap.add_argument("--root", required=True, help="variant root (one variant, e.g. outputs/lr5)")
    ap.add_argument("--updates", type=int, default=100, help="training length of the variant (m7i/m7p 60, lr5 100)")
    a = ap.parse_args()
    global STOP_AFTER
    STOP_AFTER = a.updates
    PENDING_MODE = a.pending
    if a.delete and a.pending:
        ap.error("--delete and --pending are exclusive")
    configure(Path(a.root).resolve())
    GRADES.mkdir(parents=True, exist_ok=True)
    found = sorted(p.name for p in R.glob("seed*_*") if re.fullmatch(r"seed(\d+)_(tree|chain)", p.name))
    seeds = sorted(a.seeds) if a.seeds else sorted({seed_of(r) for r in found})
    runs = [f"seed{S}_{m}" for S in seeds for m in ("tree", "chain")]  # both arms, started or not

    # pre-grade every eval in parallel (cached on disk)
    nodes = [BASE] + [(run, s) for run in runs if (R / run).exists() and not failed(run) for s in steps(run)]
    jobs = [
        (grade_tag(n, evaldir(n, s)), s, n[1], evaldir(n, s) / "predictions.jsonl")
        for n in nodes
        for s in SETS
        if has_eval(n, s)
    ]
    jobs = [j for j in jobs if not (GRADES / f"{j[0]}_x_{j[1]}_{j[2]:03d}.json").exists()]
    if jobs:
        with Pool(min(len(jobs), 64)) as pool:
            list(pool.imap_unordered(gradejob, jobs))
    cache = {}

    # pairs: (kind, x = the candidate (later / tree), y = the reference (earlier / chain))
    pairs = []
    for run in runs:
        if failed(run):
            continue
        traj = [BASE] + [(run, s) for s in steps(run)]
        for early, late in combinations(traj, 2):
            pairs.append(("within", late, early))
    for S in seeds:
        tree, chain = f"seed{S}_tree", f"seed{S}_chain"
        all_steps = set(range(SAVE_STEPS, STOP_AFTER + 1, SAVE_STEPS))
        for s in sorted(all_steps):
            pairs.append(("tree_vs_chain", (tree, s), (chain, s)))
    pairs = list(dict.fromkeys(pairs))

    report, keep = [], set()
    for kind, x, y in pairs:
        entry = {"kind": kind, "x": x, "y": y, "seed": seed_of(x[0])}
        mx, my = counts(x, "math500", cache), counts(y, "math500", cache)
        if mx is None or my is None:
            states = {"x": member_state(x), "y": member_state(y)}
            entry["status"] = "unscreenable" if "impossible" in states.values() else "not_yet"
            entry["members"] = states
            report.append(entry)
            continue
        gmin, vmin = WITHIN if kind == "within" else TVC
        m500 = {g: (mx[g][0] - my[g][0], mx[g][1] - my[g][1]) for g in ("stored", "strict_revote")}
        screen = {g: d[0] <= gmin and d[1] >= vmin for g, d in m500.items()}
        entry.update(
            {
                "math500": m500,
                "screen_pass": screen,
                "grader_disagree_screen": screen["stored"] != screen["strict_revote"],
                "math500_counts": {"x": mx, "y": my},
            }
        )
        if not any(screen.values()):
            entry["status"] = "negative"
            report.append(entry)
            continue
        ox, oy = counts(x, "heldout500", cache), counts(y, "heldout500", cache)
        if ox is None or oy is None:
            entry["status"] = "pending"
            entry["heldout500"] = None
            keep.update([x, y])
        else:
            hd = {g: (ox[g][0] - oy[g][0], ox[g][1] - oy[g][1]) for g in ("stored", "strict_revote")}
            conf = {g: d[0] <= CONFIRM[0] and d[1] >= CONFIRM[1] for g, d in hd.items()}
            entry.update(
                {
                    "heldout500": hd,
                    "confirm_pass": conf,
                    "heldout500_counts": {"x": ox, "y": oy},
                    "grader_disagree_confirm": conf["stored"] != conf["strict_revote"],
                    "status": "confirmed" if all(conf.values()) else "failed",
                }
            )
            if entry["status"] == "confirmed":
                keep.update([x, y])
        report.append(entry)

    # pending evaluations
    def run_model(node):
        if node == BASE:
            f = R / "gate" / "sampler_final.json"
            model = json.loads(f.read_text()).get("model") if f.exists() else None
            return model or str(M)
        return str(ckpt(node))

    def line(setname, node):
        run, step = node
        return " ".join(
            [
                setname,
                run,
                method_of(run),
                str(step),
                run_model(node),
                str((R / "base" if node == BASE else R / run) / SETS[setname][0]),
                str(B / "data" / SETS[setname][1]),
            ]
        )

    pend_h, pend_m = [], []
    if not has_eval(BASE, "heldout500"):
        pend_h.append(BASE)
    for r in report:
        if r["status"] == "pending":
            for n in (r["x"], r["y"]):
                if not has_eval(n, "heldout500") and n not in pend_h and (n == BASE or ckpt_ready(n)):
                    pend_h.append(n)
    if not has_eval(BASE, "math500"):
        pend_m.append(BASE)
    for run in runs:
        if (R / run).exists() and not failed(run):
            for s in steps(run):
                if not has_eval((run, s), "math500") and ckpt_ready((run, s)):
                    pend_m.append((run, s))
    pending_lines = [line("heldout500", n) for n in pend_h] + [line("math500", n) for n in pend_m]
    if a.pending:
        for ln in pending_lines:
            print(ln, flush=True)
        return

    # report
    order = {"confirmed": 0, "pending": 1, "failed": 2, "negative": 3, "not_yet": 4, "unscreenable": 5}
    for r in sorted(report, key=lambda r: (r["seed"], order[r["status"]], r["kind"], r["x"], r["y"])):
        extra = ""
        if "math500" in r:
            extra = f"math500 {r['math500']}  screen {r['screen_pass']}"
            if r.get("heldout500"):
                extra += f"  heldout500 {r['heldout500']}  confirm {r['confirm_pass']}"
        else:
            extra = f"members {r['members']}"
        log(f"{r['status']:12} {r['kind']:13} {r['x'][0]}@{r['x'][1]} vs {r['y'][0]}@{r['y'][1]}  {extra}")
    tally = {}
    for r in report:
        tally.setdefault(r["seed"], {}).setdefault(r["status"], 0)
        tally[r["seed"]][r["status"]] += 1
    log("TALLY:", json.dumps(tally))
    failed_arms = [run for run in runs if (R / run).exists() and failed(run)]
    stopped = {run: guard_stop(run) for run in runs if (R / run).exists() and guard_stop(run) is not None}
    log("FAILED arms (engineering; not screened):", failed_arms, " GUARD_STOP arms (screened up to s):", stopped)

    # settled seeds and deletions
    settled, why = {}, {}
    for S in seeds:
        missing = [
            (f"seed{S}_{m}", s)
            for m in ("tree", "chain")
            for s in expected_steps(f"seed{S}_{m}")
            if not has_eval((f"seed{S}_{m}", s), "math500")
        ]
        open_pairs = [r for r in report if r["seed"] == S and r["status"] in ("pending", "not_yet")]
        settled[S] = not missing and not open_pairs
        why[S] = {"missing_math500": missing, "open_pairs": len(open_pairs)}
    to_delete, kept = [], []
    for run in runs:
        for p in sorted((R / run / "ckpt").glob("_actor_global_step*")):
            node = (run, int(p.name.rsplit("step", 1)[1]))
            # a FAILED arm is not screened, so its weights never "tested negative": left for a manual decision
            if p.is_symlink() or node in keep or not settled[seed_of(run)] or failed(run):
                kept.append(node)
                continue
            to_delete.append(p)
    log(
        "SETTLED:",
        {S: settled[S] for S in seeds},
        " not settled because:",
        {S: why[S] for S in seeds if not settled[S]},
    )
    log("KEEP:", sorted(kept))
    log("DELETE:", [f"{p.parent.parent.name}@{p.name.rsplit('step', 1)[1]}" for p in to_delete])
    log("PENDING evals:", pending_lines)
    out_dir = R / "screen"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"screen_{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}.json"
    json.dump(
        {
            "seeds": seeds,
            "delete": a.delete,
            "rules": {"within": WITHIN, "tree_vs_chain": TVC, "confirm_both_graders": CONFIRM},
            "report": report,
            "tally": tally,
            "settled": settled,
            "not_settled_because": why,
            "failed_arms": failed_arms,
            "guard_stop": stopped,
            "kept": sorted(kept),
            "deleted": [str(p) for p in to_delete] if a.delete else [],
            "would_delete": [str(p) for p in to_delete],
            "pending": pending_lines,
        },
        open(out, "w"),
        indent=1,
        default=str,
    )
    if a.delete:
        for p in to_delete:
            shutil.rmtree(p)
        log(f"deleted {len(to_delete)} checkpoints; log {out}")
    else:
        log(f"dry run: would delete {len(to_delete)} checkpoints (~{len(to_delete) * 15.2:.0f} GB); log {out}")


if __name__ == "__main__":
    sys.setrecursionlimit(10000)
    main()
