#!/usr/bin/env python3
"""Build math_heldout_ext.jsonl (2026-12-15): every remaining clean MATH test problem, for the "convincing" check.

Pool = the clean held-out pool of D/build_data.py (D = this directory; run build_data.py first), rebuilt here with D's
own functions (norm, key2, Index, ...; imported from D/build_data.py, nothing written to D) from the same sources (sha256
checked against D/manifest.json):
  Hendrycks test rows outside MATH500 (PRM800K test/ rows), not exact/near (w40 | g10 | sim) train_30k, minimal_1600,
  math_train_1600 or MATH500; not verbatim in any Hendrycks-train row; parse_answer(answer) non-empty; raw and
  chat-templated prompt <= 1024 tokens (pilot tokenizer, as D); exact-text repeats removed (first in hash order).
  The rebuild must reproduce D's pool count (funnel) and D's math_heldout500.jsonl byte for byte, or the build stops.
Ext = pool minus the 500 rows of math_heldout500, minus any row that is an exact or near duplicate (same w40 | g10 | sim
rules) of a math_heldout500 row (ext must be fresh evidence, not a near copy of a confirmation item). No stratification:
all remaining rows. Within ext, exact-text repeats are already removed (same rule as heldout500); within-ext near pairs
are reported, not removed (same rule as heldout500).
Order: sha256(SALT_HELDOUT + unique_id) ascending (D's held-out salt). Row format = math_heldout500 (Question, solution,
Answer, subject, level, unique_id).
Outputs in --out (default D): math_heldout_ext.jsonl, math_heldout_ext.manifest.json, SHA256SUMS.ext.
Run (CPU): CUDA_VISIBLE_DEVICES= TREERL_DIR=<TreeRL> python3 build_ext_data.py [--out DIR]
"""

import argparse
import collections
import hashlib
import importlib.util
import json
import os
import sys
import time

sys.dont_write_bytecode = True  # D and P are read only: no __pycache__ there
D = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("bd", D + "/build_data.py")
bd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bd)  # defines only (main() is guarded)

EXT_NAME = "math_heldout_ext.jsonl"
EXPECT_POOL = 2272  # D/manifest.json heldout funnel_sequential.minus_exact_text_repeats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=D)
    out = os.path.abspath(ap.parse_args().out)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    dman = json.load(open(os.path.join(D, "manifest.json"), encoding="utf-8"))
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(bd.TOKENIZER, trust_remote_code=True)

    # ---- sources: same files as D's build (sha256 equal to D/manifest.json) ----
    src = {k: v["path"] for k, v in dman["sources"].items()}
    sources = {k: {"path": p, "sha256": bd.sha256_file(p)} for k, p in src.items()}
    bad = [k for k in sources if sources[k]["sha256"] != dman["sources"][k]["sha256"]]
    assert not bad, f"source sha256 differs from D/manifest.json: {bad}"
    frozen = {}
    for f in ("math_train_1600.jsonl", "math_heldout500.jsonl", "math500.jsonl"):
        p = os.path.join(D, f)
        frozen[f] = {"path": p, "sha256": bd.sha256_file(p)}
        assert frozen[f]["sha256"] == dman["outputs"][f]["sha256"], f"{f} differs from D/manifest.json"

    prm = bd.arrow(src["prm800k_train_arrow"])
    train30 = bd.read_jsonl(src["train_30k"])
    min1600 = bd.read_jsonl(src["minimal_1600"])
    m500 = bd.read_jsonl(src["minimal_math500"])
    train = bd.read_jsonl(frozen["math_train_1600.jsonl"]["path"])
    held = bd.read_jsonl(frozen["math_heldout500.jsonl"]["path"])

    seen, tr_rows, te_rows = set(), [], []
    for r in prm:  # D: drop repeated unique_ids (keep first), split by prefix
        if r["unique_id"] in seen:
            continue
        seen.add(r["unique_id"])
        (tr_rows if r["unique_id"].startswith("train/") else te_rows).append(r)
    m500_raw = [r["Question"] for r in m500]
    t30_raw = [r["text"] for r in train30]
    m1600_raw = [r["text"] for r in min1600]
    train_raw = [r["text"] for r in train]  # = D's train_raw (same texts, same order; file sha checked)
    held_raw = [r["Question"] for r in held]

    def lengths(text):
        raw = len(tok.encode(text, add_special_tokens=False))
        chat = len(
            tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True)
        )
        return raw, chat

    # ---- D's held-out pool, step by step (D/build_data.py main(), held-out part) ----
    te_n = [bd.key2(r["problem"]) for r in te_rows]
    te_idx = bd.Index([r["problem"] for r in te_rows])
    hits = {
        "train_30k": te_idx.match(t30_raw),
        "minimal_1600": te_idx.match(m1600_raw),
        "math_train_1600": te_idx.match(train_raw),
        "MATH500": te_idx.match(m500_raw),
    }
    hfun = {"hendrycks_test_rows_outside_math500_prm800k": len(te_rows)}
    hpool = list(range(len(te_rows)))
    for name, h in hits.items():
        hpool = [i for i in hpool if i not in h]
        hfun["minus_exact_or_near_" + name] = len(hpool)
    tr_exact = {bd.norm(r["problem"]) for r in tr_rows} | {bd.key2(r["problem"]) for r in tr_rows}
    in_tr = {i for i in hpool if bd.norm(te_rows[i]["problem"]) in tr_exact or te_n[i] in tr_exact}
    hpool = [i for i in hpool if i not in in_tr]
    hfun["minus_verbatim_in_hendrycks_train_7499"] = len(hpool)
    hpool = [i for i in hpool if bd.parse_answer(te_rows[i]["answer"] or "")]
    hfun["minus_answer_not_parsed_by_math_verifier"] = len(hpool)
    hl = {i: lengths(te_rows[i]["problem"]) for i in hpool}
    hpool = [i for i in hpool if max(hl[i]) <= bd.MAX_PROMPT_TOKENS]
    hfun["minus_prompt_over_1024_tokens"] = len(hpool)
    hpool.sort(key=lambda i: bd.hkey(bd.SALT_HELDOUT, te_rows[i]["unique_id"]))
    dedup, used = [], set()
    for i in hpool:
        if te_n[i] not in used:
            used.add(te_n[i])
            dedup.append(i)
    hfun["minus_exact_text_repeats"] = len(dedup)
    dfun = dman["heldout"]["funnel_sequential"]
    assert all(hfun[k] == dfun[k] for k in hfun), ("pool funnel differs from D", hfun, dfun)
    assert len(dedup) == EXPECT_POOL

    # reproduce D's heldout500 selection exactly (MATH500 subject x level cells, first n in hash order)
    need = collections.Counter((r["subject"], r["level"]) for r in m500)
    by_cell = collections.defaultdict(list)
    for i in dedup:
        by_cell[(te_rows[i]["subject"], te_rows[i]["level"])].append(i)
    hchosen = sorted(
        (i for cell, n in need.items() for i in by_cell[cell][:n]),
        key=lambda i: bd.hkey(bd.SALT_HELDOUT, te_rows[i]["unique_id"]),
    )

    def row(i):
        r = te_rows[i]
        return {
            "Question": r["problem"],
            "solution": r["solution"],
            "Answer": r["answer"],
            "subject": r["subject"],
            "level": r["level"],
            "unique_id": r["unique_id"],
        }

    rebuilt = "".join(json.dumps(row(i), ensure_ascii=False) + "\n" for i in hchosen).encode("utf-8")
    assert hashlib.sha256(rebuilt).hexdigest() == frozen["math_heldout500.jsonl"]["sha256"], "heldout500 not reproduced"
    held_ids = {r["unique_id"] for r in held}
    assert held_ids == {te_rows[i]["unique_id"] for i in hchosen}

    # ---- ext = pool - heldout500 - exact/near duplicates of heldout500 ----
    efun = {"pool": len(dedup)}
    cand = [i for i in dedup if te_rows[i]["unique_id"] not in held_ids]
    efun["minus_math_heldout500_rows"] = len(cand)
    hm = bd.Index([te_rows[i]["problem"] for i in cand]).match(held_raw)
    near_held = [
        {
            "unique_id": te_rows[cand[q]]["unique_id"],
            "matches": [{"heldout500_unique_id": held[ri]["unique_id"], "kind": k, "score": s} for ri, k, s in v],
        }
        for q, v in sorted(hm.items())
    ]
    excl_kinds = bd.kinds(hm, list(hm))
    ext_idx = [i for q, i in enumerate(cand) if q not in hm]
    efun["minus_exact_or_near_math_heldout500"] = len(ext_idx)
    ext_rows = [row(i) for i in ext_idx]
    ext_raw = [r["Question"] for r in ext_rows]

    # ---- builder-side overlap checks on the output (D's matcher; all must be 0) ----
    def pair_count(a_texts, b_texts):
        m = bd.Index(a_texts).match(b_texts)
        return dict(a_items_matched=len(m), **bd.kinds(m, list(m)))

    overlap = {
        "ext_vs_MATH500": pair_count(ext_raw, m500_raw),
        "ext_vs_math_heldout500": pair_count(ext_raw, held_raw),
        "ext_vs_math_train_1600": pair_count(ext_raw, train_raw),
        "ext_vs_train_30k": pair_count(ext_raw, t30_raw),
        "ext_vs_minimal_1600": pair_count(ext_raw, m1600_raw),
    }
    for k, v in overlap.items():
        assert v["a_items_matched"] == 0, (k, v)
    overlap["ext_vs_hendrycks_train_7499_verbatim"] = sum(
        bd.norm(t) in tr_exact or bd.key2(t) in tr_exact for t in ext_raw
    )
    assert overlap["ext_vs_hendrycks_train_7499_verbatim"] == 0
    overlap["within_ext_exact_repeats"] = len(ext_raw) - len({bd.key2(t) for t in ext_raw})
    assert overlap["within_ext_exact_repeats"] == 0
    wm = bd.Index(ext_raw).match(ext_raw)  # self-match: drop the diagonal
    wpairs = sorted({tuple(sorted((q, ri))) for q, v in wm.items() for ri, _, _ in v if ri != q})
    overlap["within_ext_near_pairs_info_only"] = {
        "pairs": len(wpairs),
        "items_involved": len({x for p in wpairs for x in p}),
        "examples": [[ext_rows[a]["unique_id"], ext_rows[b]["unique_id"]] for a, b in wpairs[:10]],
        "note": "not removed: heldout500 and MATH500 keep near siblings within a set too (only exact repeats removed)",
    }

    # ---- write ----
    p_ext = os.path.join(out, EXT_NAME)
    bd.write_jsonl(p_ext, ext_rows)
    sha_ext = bd.sha256_file(p_ext)
    tk = [hl[i] for i in ext_idx]
    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "purpose": 'm7i/m7p "convincing" check: a big fresh MATH-test confirmation set (pre-registered rule in '
        "B/README.md and B/DEVIATIONS.md item 16)",
        "builder": {
            "path": os.path.abspath(__file__),
            "sha256": bd.sha256_file(os.path.abspath(__file__)),
            "command": "CUDA_VISIBLE_DEVICES= PYTHONPATH=" + bd.TREERL + ":<runtime_env_20260915 "
            "site-packages> python3 scripts/build_ext_data.py",
            "reuses": {"path": D + "/build_data.py", "sha256": bd.sha256_file(D + "/build_data.py")},
        },
        "sources": sources,
        "frozen_inputs": frozen,
        "rule": {
            "pool": "D held-out pool (D/manifest.json selection.heldout_rule without the stratified pick): "
            + dman["selection"]["heldout_rule"],
            "ext": "pool minus the 500 math_heldout500 rows, minus rows exact or near (w40 | g10 | sim, D "
            "definitions) to any math_heldout500 row; all remaining rows",
            "order": "sha256(salt_heldout + unique_id) ascending",
            "salt_heldout": bd.SALT_HELDOUT,
            "near_duplicate": dman["selection"]["near_duplicate"],
            "normalization": dman["selection"]["normalization"],
            "max_prompt_tokens": bd.MAX_PROMPT_TOKENS,
            "tokenizer": bd.TOKENIZER,
        },
        "checks": {
            "pool_funnel_equals_D": True,
            "math_heldout500_reproduced_byte_identical": True,
            "sources_sha256_equal_D_manifest": True,
        },
        "pool_funnel_sequential": hfun,
        "ext_funnel": efun,
        "excluded_near_or_exact_math_heldout500": {"kinds": excl_kinds, "rows": near_held},
        "subject_x_level": bd.cell_table(ext_rows, lambda r: r["subject"], lambda r: r["level"]),
        "level": bd.table(ext_rows, lambda r: r["level"]),
        "subject": bd.table(ext_rows, lambda r: r["subject"]),
        "prompt_tokens_raw_max": max(a for a, _ in tk),
        "prompt_tokens_chat_max": max(b for _, b in tk),
        "prompt_tokens_chat_mean": round(sum(b for _, b in tk) / len(tk), 1),
        "overlap_checks_builder": overlap,
        "outputs": {
            EXT_NAME: {"path": p_ext, "rows": len(ext_rows), "sha256": sha_ext, "keys": list(ext_rows[0].keys())}
        },
        "build_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(out, "math_heldout_ext.manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)
        f.write("\n")
    with open(os.path.join(out, "SHA256SUMS.ext"), "w") as f:
        f.write(f"{sha_ext}  {EXT_NAME}\n")
    print(
        json.dumps(
            {
                "pool_funnel": hfun,
                "ext_funnel": efun,
                "excluded_vs_heldout500": excl_kinds,
                "overlap": {k: v for k, v in overlap.items() if k != "within_ext_near_pairs_info_only"},
                "within_ext_near_pairs": overlap["within_ext_near_pairs_info_only"]["pairs"],
                "rows": len(ext_rows),
                "sha256": sha_ext,
                "seconds": manifest["build_seconds"],
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
