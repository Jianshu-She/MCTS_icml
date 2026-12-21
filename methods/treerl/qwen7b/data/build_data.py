#!/usr/bin/env python3
"""Build the one-to-one MATH data (2026-12-14): train on Hendrycks MATH train, evaluate on MATH test.

Outputs (in --out, default: this directory):
  math_train_1600.jsonl  1,600 MATH-train prompts, Level 3-5, row format of the pilot's minimal_1600
                         ({"text","data_type":"stem","label","_id"}), ordered by sha256(SALT_TRAIN + unique_id).
  math_heldout500.jsonl  500 MATH-test problems outside MATH500, disjoint (exact + near-duplicate) from train_30k,
                         minimal_1600, math_train_1600 and MATH500, stratified to MATH500's subject x level counts,
                         row format of minimal_math500 ({"Question","solution","Answer","subject","level","unique_id"}),
                         ordered by sha256(SALT_HELDOUT + unique_id).
  math500.jsonl          byte copy of the pilot's minimal_math500.jsonl (screen set; pilot file untouched).
  manifest.json          sources, sha256s, salts, filters, counts, tables, overlap checks.

Matching: norm() = NFKC + lower-case, LaTeX spacing / \\left / \\right / $ / ~ / whitespace removed, \\dfrac and
\\tfrac -> \\frac (as in analysis_20261214/one_to_one_plan.md); key2() = markup-insensitive [a-z0-9] key. Exact = equal
norm() or equal key2(). Near duplicate = (w40) the two texts share at least 50 % of the 40-character norm() windows
(all offsets) of either text, or a norm() text shorter than 40 characters is contained in the other (plan definition);
or (g10) the Jaccard similarity of their 10-character key2() grams is at least 0.5 (added after the independent check
found LaTeX-formatting variants, e.g. 4^a vs 4^{a}, and same-template problems that w40 misses); or (sim) the LCS
ratio 2*LCS/(len a + len b) of their key2() or alnum() strings is at least 0.8 (same-template siblings with a few numbers
or words changed; every pair checked).
CPU only. Needs a TreeRL checkout with datasets/ (TREERL_DIR), the HF datasets Mai0313/prm800k and
DigitalLearningGmbH/math-lighteval in the HF datasets cache (HF_DATASETS_CACHE), and the 1.5B tokenizer (TOKENIZER):
  CUDA_VISIBLE_DEVICES= TREERL_DIR=<TreeRL> python3 build_data.py
"""

from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import re
import shutil
import sys
import unicodedata

import numpy as np
import pyarrow.ipc as ipc
from rapidfuzz import fuzz, process

TREERL = os.environ["TREERL_DIR"]
DS = TREERL + "/datasets/"
TOKENIZER = os.environ.get("TOKENIZER", "Qwen/Qwen2.5-Math-1.5B-Instruct")
HF = os.path.join(os.path.expanduser(os.environ.get("HF_DATASETS_CACHE", "~/.cache/huggingface/datasets")), "")
PRM_DIR = glob.glob(HF + "Mai0313___prm800k/*/*/*/")[0]
LT_DIR = glob.glob(HF + "DigitalLearningGmbH___math-lighteval/*/*/*/")[0]

SALT_TRAIN = "math-onetoone-20261214-train:"
SALT_HELDOUT = "math-onetoone-20261214-heldout:"
N_TRAIN = 1600
N_HELDOUT = 500
TRAIN_LEVELS = (3, 4, 5)
MAX_PROMPT_TOKENS = 1024
W = 40
G = 10
NEAR_FRAC = 0.5
SIM = 0.8

sys.path.insert(0, TREERL)
from openrlhf.utils.math_verifier import parse_answer  # noqa: E402


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hkey(salt, uid):
    return hashlib.sha256((salt + uid).encode("utf-8")).hexdigest()


def arrow(path):
    try:
        return ipc.open_stream(path).read_all().to_pylist()
    except Exception:
        return ipc.open_file(path).read_all().to_pylist()


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def norm(s):
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = re.sub(r"\\[,;!: ]", "", s)
    s = s.replace("\\left", "").replace("\\right", "").replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("$", "").replace("~", "")
    return re.sub(r"\s+", "", s)


_FMT = re.compile(
    r"\\(?:text|textit|textbf|textrm|mathrm|mathit|mbox|emph|displaystyle|left|right|dfrac|tfrac|"
    r"frac|operatorname|bigl|bigr|big|Big)(?![a-zA-Z])"
)


def key2(s):
    """Markup-insensitive key: NFKC, formatting commands dropped, then only [a-z0-9] kept (so 4^a == 4^{a})."""
    s = _FMT.sub("", unicodedata.normalize("NFKC", s or ""))
    return re.sub(r"[^a-z0-9]", "", s.lower())


def alnum(s):
    """Plain key: NFKC, lower, only [a-z0-9] kept (LaTeX command names stay as letters)."""
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKC", s or "").lower())


def windows(n):
    if len(n) < W:
        return {n} if n else set()
    return {n[i : i + W] for i in range(len(n) - W + 1)}


def grams(k):
    if len(k) < G:
        return {k} if k else set()
    return {k[i : i + G] for i in range(len(k) - G + 1)}


class Index:
    """Exact + near-duplicate matcher over a fixed list of raw query texts.

    exact: norm() equal, or key2() equal.
    near:  (w40) shared distinct 40-char windows of norm() >= 0.5 of either text's windows; a norm() text under 40 chars
           contained in the other; or (g10) Jaccard of the distinct 10-grams of key2() >= 0.5 (catches LaTeX-formatting
           variants and same-template problems of similar length with a few changed numbers/words); or (sim) LCS ratio
           2*LCS/(len a + len b) of the key2() strings or of the alnum() strings >= 0.8 (same-template siblings),
           computed for every pair (rapidfuzz fuzz.ratio).
    """

    def __init__(self, raw):
        self.texts = [norm(t) for t in raw]
        self.keys = [key2(t) for t in raw]
        self.akeys = [alnum(t) for t in raw]
        self.wins = [windows(t) for t in self.texts]
        self.grs = [grams(k) for k in self.keys]
        self.inv = collections.defaultdict(list)
        for i, ws in enumerate(self.wins):
            if len(self.texts[i]) >= W:
                for w in ws:
                    self.inv[w].append(i)
        self.ginv = collections.defaultdict(list)
        for i, gs in enumerate(self.grs):
            for g in gs:
                self.ginv[g].append(i)
        self.exact = collections.defaultdict(list)
        self.kexact = collections.defaultdict(list)
        for i, (t, k) in enumerate(zip(self.texts, self.keys)):
            self.exact[t].append(i)
            self.kexact[k].append(i)
        self.short = [i for i, t in enumerate(self.texts) if 0 < len(t) < W]

    def match(self, refs_raw):
        """Returns {query index: [(ref index, 'exact'|'near_w40'|'near_g10'|'near_sim', score)]}."""
        out = collections.defaultdict(list)
        for ri, raw in enumerate(refs_raw):
            r, k = norm(raw), key2(raw)
            if not r:
                continue
            ex = set(self.exact.get(r, ())) | (set(self.kexact.get(k, ())) if k else set())
            for qi in ex:
                out[qi].append((ri, "exact", 1.0))
            if len(r) >= W:
                rw = windows(r)
                cnt = collections.Counter()
                for w in rw:
                    for qi in self.inv.get(w, ()):
                        cnt[qi] += 1
                for qi, c in cnt.items():
                    if qi in ex:
                        continue
                    f = max(c / len(self.wins[qi]), c / len(rw))
                    if f >= NEAR_FRAC:
                        out[qi].append((ri, "near_w40", round(f, 4)))
                for qi in self.short:  # short query contained in the reference
                    if qi not in ex and self.texts[qi] in r:
                        out[qi].append((ri, "near_w40", 1.0))
            else:  # short reference contained in a query
                for qi, t in enumerate(self.texts):
                    if qi not in ex and r in t:
                        out[qi].append((ri, "near_w40", 1.0))
            rg = grams(k)
            gc = collections.Counter()
            for g in rg:
                for qi in self.ginv.get(g, ()):
                    gc[qi] += 1
            for qi, c in gc.items():
                if qi in ex:
                    continue
                f = c / (len(self.grs[qi]) + len(rg) - c)  # Jaccard
                if f >= NEAR_FRAC:
                    out[qi].append((ri, "near_g10", round(f, 4)))
        # (sim) exhaustive over all pairs: LCS ratio of key2() or of alnum() >= SIM (rapidfuzz, C++), in ref chunks
        for keys_q, keyf in ((self.keys, key2), (self.akeys, alnum)):
            keys_r = [keyf(t) for t in refs_raw]
            for lo in range(0, len(keys_r), 4000):
                mat = process.cdist(
                    keys_q,
                    keys_r[lo : lo + 4000],
                    scorer=fuzz.ratio,
                    score_cutoff=SIM * 100,
                    dtype=np.float32,
                    workers=16,
                )
                for qi, rj in np.argwhere(mat >= SIM * 100):
                    qi, ri = int(qi), lo + int(rj)
                    if keys_q[qi] and keys_r[ri] and all(x != ri for x, _, _ in out.get(qi, ())):
                        out[qi].append((ri, "near_sim", round(float(mat[qi, rj]) / 100, 4)))
        return out


def kinds(h, idx):
    """Count matched query items by strongest kind: exact > near_w40 > near_g10 > near_sim."""
    c = collections.Counter()
    for i in idx:
        ks = {k for _, k, _ in h[i]}
        c[
            "exact"
            if "exact" in ks
            else "near_w40"
            if "near_w40" in ks
            else "near_g10_only"
            if "near_g10" in ks
            else "near_sim_only"
        ] += 1
    return {k: c[k] for k in ("exact", "near_w40", "near_g10_only", "near_sim_only")}


def table(rows, key):
    return dict(sorted(collections.Counter(key(r) for r in rows).items()))


def cell_table(rows, subj, lev):
    t = collections.defaultdict(dict)
    for (s, l), c in sorted(collections.Counter((subj(r), lev(r)) for r in rows).items()):
        t[s][str(l)] = c
    return dict(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    args = ap.parse_args()
    out = args.out
    os.makedirs(out, exist_ok=True)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER, trust_remote_code=True)

    src = {
        "prm800k_train_arrow": PRM_DIR + "prm800k-train.arrow",
        "prm800k_test_arrow": PRM_DIR + "prm800k-test.arrow",
        "lighteval_math_train_arrow": LT_DIR + "math-lighteval-train.arrow",
        "lighteval_math_test_arrow": LT_DIR + "math-lighteval-test.arrow",
        "train_30k": DS + "train/train_30k.jsonl",
        "minimal_1600": DS + "train/minimal_1600.jsonl",
        "minimal_math500": DS + "eval/minimal_math500.jsonl",
        "MATH500": DS + "eval/MATH500.jsonl",
        "tokenizer_json": TOKENIZER + "/tokenizer.json",
        "tokenizer_config_json": TOKENIZER + "/tokenizer_config.json",
        "math_verifier_py": TREERL + "/openrlhf/utils/math_verifier.py",
    }
    sources = {k: {"path": p, "sha256": sha256_file(p)} for k, p in src.items()}

    prm = arrow(src["prm800k_train_arrow"])
    prm_test = arrow(src["prm800k_test_arrow"])
    lt_train = arrow(src["lighteval_math_train_arrow"])
    lt_test = arrow(src["lighteval_math_test_arrow"])
    train30 = read_jsonl(src["train_30k"])
    min1600 = read_jsonl(src["minimal_1600"])
    m500 = read_jsonl(src["minimal_math500"])
    for k, rows in [
        ("prm800k_train_arrow", prm),
        ("prm800k_test_arrow", prm_test),
        ("lighteval_math_train_arrow", lt_train),
        ("lighteval_math_test_arrow", lt_test),
        ("train_30k", train30),
        ("minimal_1600", min1600),
        ("minimal_math500", m500),
    ]:
        sources[k]["rows"] = len(rows)
    sources["minimal_math500"]["note"] = "byte-identical to MATH500.jsonl; the file evaluate_checkpoint.py uses"
    sources["prm800k_train_arrow"]["note"] = (
        'PRM800K "train" split = 7,499 Hendrycks-train rows (unique_id train/...) '
        "+ 4,501 Hendrycks-test rows outside MATH500 (unique_id test/...); "
        "field answer = gold answer"
    )
    checks = {}

    # MATH500 file vs PRM800K test (field mapping used for the held-out rows)
    pt = {r["unique_id"]: r for r in prm_test}
    checks["math500_rows_equal_prm800k_test_rows"] = sum(
        r["unique_id"] in pt
        and r["Question"] == pt[r["unique_id"]]["problem"]
        and r["solution"] == pt[r["unique_id"]]["solution"]
        and r["Answer"] == pt[r["unique_id"]]["answer"]
        and r["subject"] == pt[r["unique_id"]]["subject"]
        and r["level"] == pt[r["unique_id"]]["level"]
        for r in m500
    )
    assert checks["math500_rows_equal_prm800k_test_rows"] == 500

    # split PRM800K "train" into Hendrycks train / test-other; drop repeated unique_ids (keep first)
    seen, dup_ids = set(), []
    tr_rows, te_rows = [], []
    for r in prm:
        if r["unique_id"] in seen:
            dup_ids.append(r["unique_id"])
            continue
        seen.add(r["unique_id"])
        (tr_rows if r["unique_id"].startswith("train/") else te_rows).append(r)
    checks["prm800k_duplicate_unique_ids_dropped"] = dup_ids
    checks["prm800k_train_prefix_rows"] = len(tr_rows)
    checks["prm800k_test_prefix_rows"] = len(te_rows)
    lt_tr_set = {norm(x["problem"]) for x in lt_train}
    lt_te_set = {norm(x["problem"]) for x in lt_test}
    checks["train_prefix_rows_found_in_hendrycks_train"] = sum(norm(r["problem"]) in lt_tr_set for r in tr_rows)
    checks["test_prefix_rows_found_in_hendrycks_test"] = sum(norm(r["problem"]) in lt_te_set for r in te_rows)

    m500_raw = [r["Question"] for r in m500]
    t30_raw = [r["text"] for r in train30]
    m1600_raw = [r["text"] for r in min1600]

    def lengths(text):
        raw = len(tok.encode(text, add_special_tokens=False))
        chat = len(
            tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True)
        )
        return raw, chat

    # ---------------- training set ----------------
    tr_n = [key2(r["problem"]) for r in tr_rows]  # within-set exact-repeat key
    tr_idx = Index([r["problem"] for r in tr_rows])
    tr_vs_m500 = tr_idx.match(m500_raw)
    funnel = {"hendrycks_train_rows": len(tr_rows)}
    pool = [i for i, r in enumerate(tr_rows) if r["level"] in TRAIN_LEVELS]
    funnel["level_3_5"] = len(pool)
    ex_m500 = [i for i in pool if i in tr_vs_m500]
    funnel["minus_exact_or_near_MATH500"] = len(pool) - len(ex_m500)
    pool = [i for i in pool if i not in tr_vs_m500]
    unparsed = [i for i in pool if not parse_answer(tr_rows[i]["answer"] or "")]
    pool = [i for i in pool if parse_answer(tr_rows[i]["answer"] or "")]
    funnel["minus_answer_not_parsed_by_math_verifier"] = len(pool)
    tl = {i: lengths(tr_rows[i]["problem"]) for i in pool}
    too_long = [i for i in pool if max(tl[i]) > MAX_PROMPT_TOKENS]
    pool = [i for i in pool if max(tl[i]) <= MAX_PROMPT_TOKENS]
    funnel["minus_prompt_over_1024_tokens"] = len(pool)
    pool.sort(key=lambda i: hkey(SALT_TRAIN, tr_rows[i]["unique_id"]))
    chosen, used_text, skipped_dup = [], set(), 0
    for i in pool:
        if tr_n[i] in used_text:
            skipped_dup += 1
            continue
        used_text.add(tr_n[i])
        chosen.append(i)
        if len(chosen) == N_TRAIN:
            break
    assert len(chosen) == N_TRAIN, len(chosen)
    funnel["exact_text_repeats_skipped_before_reaching_1600"] = skipped_dup
    funnel["selected"] = len(chosen)
    train_rows = [
        {
            "text": tr_rows[i]["problem"],
            "data_type": "stem",
            "label": tr_rows[i]["answer"],
            "_id": tr_rows[i]["unique_id"],
        }
        for i in chosen
    ]
    train_raw = [tr_rows[i]["problem"] for i in chosen]

    # ---------------- held-out set ----------------
    te_n = [key2(r["problem"]) for r in te_rows]  # within-set exact-repeat key
    te_idx = Index([r["problem"] for r in te_rows])
    hits = {
        "train_30k": te_idx.match(t30_raw),
        "minimal_1600": te_idx.match(m1600_raw),
        "math_train_1600": te_idx.match(train_raw),
        "MATH500": te_idx.match(m500_raw),
    }
    hfun = {"hendrycks_test_rows_outside_math500_prm800k": len(te_rows)}
    hpool = list(range(len(te_rows)))
    excl = {}
    for name, h in hits.items():
        ex = [i for i in hpool if i in h]
        excl[name] = kinds(h, ex)
        hpool = [i for i in hpool if i not in h]
        hfun["minus_exact_or_near_" + name] = len(hpool)
    # also drop verbatim (norm or key2 equal) copies of any Hendrycks-train row (MATH's own train/test repeats)
    tr_exact = {norm(r["problem"]) for r in tr_rows} | {key2(r["problem"]) for r in tr_rows}
    in_tr = [i for i in hpool if norm(te_rows[i]["problem"]) in tr_exact or te_n[i] in tr_exact]
    excl["hendrycks_train_7499_verbatim"] = {"exact": len(in_tr)}
    hpool = [i for i in hpool if i not in set(in_tr)]
    hfun["minus_verbatim_in_hendrycks_train_7499"] = len(hpool)
    # per-reference totals over all 4,500 (not sequential)
    totals = {name: kinds(h, list(h)) for name, h in hits.items()}
    totals["hendrycks_train_7499_verbatim"] = {
        "exact": sum(norm(r["problem"]) in tr_exact or te_n[i] in tr_exact for i, r in enumerate(te_rows))
    }
    hunparsed = [i for i in hpool if not parse_answer(te_rows[i]["answer"] or "")]
    hpool = [i for i in hpool if parse_answer(te_rows[i]["answer"] or "")]
    hfun["minus_answer_not_parsed_by_math_verifier"] = len(hpool)
    hl = {i: lengths(te_rows[i]["problem"]) for i in hpool}
    hpool = [i for i in hpool if max(hl[i]) <= MAX_PROMPT_TOKENS]
    hfun["minus_prompt_over_1024_tokens"] = len(hpool)
    hpool.sort(key=lambda i: hkey(SALT_HELDOUT, te_rows[i]["unique_id"]))
    dedup, used_text = [], set()
    for i in hpool:
        if te_n[i] not in used_text:
            used_text.add(te_n[i])
            dedup.append(i)
    hfun["minus_exact_text_repeats"] = len(dedup)
    need = collections.Counter((r["subject"], r["level"]) for r in m500)
    by_cell = collections.defaultdict(list)
    for i in dedup:  # already in hash order
        by_cell[(te_rows[i]["subject"], te_rows[i]["level"])].append(i)
    short = {f"{s}|L{l}": (n, len(by_cell[(s, l)])) for (s, l), n in need.items() if len(by_cell[(s, l)]) < n}
    assert not short, short
    hchosen = [i for cell, n in need.items() for i in by_cell[cell][:n]]
    hchosen.sort(key=lambda i: hkey(SALT_HELDOUT, te_rows[i]["unique_id"]))
    assert len(hchosen) == N_HELDOUT
    hfun["selected"] = len(hchosen)
    held_rows = [
        {
            "Question": te_rows[i]["problem"],
            "solution": te_rows[i]["solution"],
            "Answer": te_rows[i]["answer"],
            "subject": te_rows[i]["subject"],
            "level": te_rows[i]["level"],
            "unique_id": te_rows[i]["unique_id"],
        }
        for i in hchosen
    ]
    held_raw = [te_rows[i]["problem"] for i in hchosen]

    # ---------------- builder-side overlap checks on the outputs ----------------
    def pair_count(a_texts, b_texts):
        m = Index(a_texts).match(b_texts)
        return dict(a_items_matched=len(m), **kinds(m, list(m)))

    overlap = {
        "math_train_1600_vs_MATH500": pair_count(train_raw, m500_raw),
        "math_train_1600_vs_math_heldout500": pair_count(train_raw, held_raw),
        "math_heldout500_vs_MATH500": pair_count(held_raw, m500_raw),
        "math_heldout500_vs_train_30k": pair_count(held_raw, t30_raw),
        "math_heldout500_vs_minimal_1600": pair_count(held_raw, m1600_raw),
        "math_train_1600_vs_train_30k_(allowed)": pair_count(train_raw, t30_raw),
        "math_train_1600_vs_minimal_1600_(allowed)": pair_count(train_raw, m1600_raw),
        "within_math_train_1600_exact_repeats": len(train_raw) - len({key2(t) for t in train_raw}),
        "within_math_heldout500_exact_repeats": len(held_raw) - len({key2(t) for t in held_raw}),
    }
    for k in [
        "math_train_1600_vs_MATH500",
        "math_train_1600_vs_math_heldout500",
        "math_heldout500_vs_MATH500",
        "math_heldout500_vs_train_30k",
        "math_heldout500_vs_minimal_1600",
    ]:
        assert overlap[k]["a_items_matched"] == 0, (k, overlap[k])

    # ---------------- write ----------------
    p_train, p_held, p_m500 = (
        os.path.join(out, f) for f in ("math_train_1600.jsonl", "math_heldout500.jsonl", "math500.jsonl")
    )
    write_jsonl(p_train, train_rows)
    write_jsonl(p_held, held_rows)
    shutil.copyfile(src["minimal_math500"], p_m500)

    tok_train = [tl[i] for i in chosen]
    tok_held = [hl[i] for i in hchosen]
    manifest = {
        "created": "2026-12-14",
        "purpose": "one-to-one math pilot: train on Hendrycks MATH train, screen on MATH500, confirm on MATH-heldout500",
        "builder": {
            "path": os.path.abspath(__file__),
            "sha256": sha256_file(os.path.abspath(__file__)),
            "command": "CUDA_VISIBLE_DEVICES= PYTHONPATH=" + TREERL + ":<runtime_env_20260915 site-packages> "
            "python3 build_data.py",
        },
        "sources": sources,
        "selection": {
            "salt_train": SALT_TRAIN,
            "salt_heldout": SALT_HELDOUT,
            "hash": "sha256(salt + PRM800K unique_id), hex, ascending",
            "train_rule": f"Hendrycks train rows, level in {list(TRAIN_LEVELS)}, not exact/near MATH500, "
            "parse_answer(answer) non-empty, raw and chat-templated prompt <= 1024 tokens; first 1600 "
            "in hash order (skipping exact-text repeats); file in hash order",
            "heldout_rule": "Hendrycks test rows outside MATH500 (PRM800K test/ rows), not exact/near train_30k, "
            "minimal_1600, math_train_1600 or MATH500, not verbatim (exact) in any Hendrycks-train row, "
            "parse_answer(answer) non-empty, prompt <= 1024 "
            "tokens, exact-text repeats removed; within each MATH500 subject x level cell the first n "
            "in hash order; file in hash order",
            "normalization": {
                "norm": 'NFKC, lower, remove \\, \\; \\! \\: "\\ ", \\left, \\right, $, ~, '
                "whitespace; \\dfrac/\\tfrac -> \\frac",
                "key2": "NFKC, drop \\text \\textit \\textbf \\textrm \\mathrm \\mathit \\mbox "
                "\\emph \\displaystyle \\left \\right \\frac \\dfrac \\tfrac "
                "\\operatorname \\big* command names, lower, keep only [a-z0-9]",
            },
            "exact_duplicate": "norm() equal or key2() equal",
            "near_duplicate": {
                "w40": f"shared distinct {W}-char windows of norm() (all offsets) / own windows >= "
                f"{NEAR_FRAC} for either text; a norm() text shorter than {W} chars contained in "
                "the other (plan definition)",
                "g10": f"Jaccard of distinct {G}-char grams of key2() >= {NEAR_FRAC} (LaTeX-formatting "
                "variants, same-template problems of similar length)",
                "sim": f"LCS ratio 2*LCS/(len a + len b) (rapidfuzz fuzz.ratio) of key2() strings or "
                f"of alnum() strings (NFKC, lower, [a-z0-9] only) >= {SIM}, every pair "
                "(same-template siblings)",
                "rule": "near duplicate if w40 or g10 or sim",
            },
            "max_prompt_tokens": MAX_PROMPT_TOKENS,
            "tokenizer": TOKENIZER,
            "label_source": "PRM800K field answer (same convention as MATH500 Answer)",
            "_id": "PRM800K unique_id (train/<subject>/<n>.json)",
        },
        "checks_on_sources": checks,
        "train": {
            "funnel": funnel,
            "excluded_near_or_exact_MATH500_L3_5": [tr_rows[i]["unique_id"] for i in ex_m500],
            "excluded_answer_not_parsed": [(tr_rows[i]["unique_id"], tr_rows[i]["answer"]) for i in unparsed],
            "excluded_prompt_too_long": [tr_rows[i]["unique_id"] for i in too_long],
            "hendrycks_train_all_levels_near_or_exact_MATH500": len(tr_vs_m500),
            "level": dict(sorted(collections.Counter(tr_rows[i]["level"] for i in chosen).items())),
            "subject": dict(sorted(collections.Counter(tr_rows[i]["subject"] for i in chosen).items())),
            "subject_x_level": cell_table([tr_rows[i] for i in chosen], lambda r: r["subject"], lambda r: r["level"]),
            "pool_level": dict(sorted(collections.Counter(tr_rows[i]["level"] for i in pool).items())),
            "prompt_tokens_raw_max": max(a for a, _ in tok_train),
            "prompt_tokens_chat_max": max(b for _, b in tok_train),
            "prompt_tokens_chat_mean": round(sum(b for _, b in tok_train) / len(tok_train), 1),
        },
        "heldout": {
            "funnel_sequential": hfun,
            "excluded_by_reference_sequential": excl,
            "overlap_of_all_4500_with_each_reference": totals,
            "excluded_answer_not_parsed": [(te_rows[i]["unique_id"], te_rows[i]["answer"]) for i in hunparsed],
            "subject_x_level": cell_table(held_rows, lambda r: r["subject"], lambda r: r["level"]),
            "MATH500_subject_x_level": cell_table(m500, lambda r: r["subject"], lambda r: r["level"]),
            "pool_subject_x_level_available": {f"{s}|L{l}": len(v) for (s, l), v in sorted(by_cell.items())},
            "level": table(held_rows, lambda r: r["level"]),
            "subject": table(held_rows, lambda r: r["subject"]),
            "prompt_tokens_raw_max": max(a for a, _ in tok_held),
            "prompt_tokens_chat_max": max(b for _, b in tok_held),
        },
        "MATH500_screen": {"level": table(m500, lambda r: r["level"]), "subject": table(m500, lambda r: r["subject"])},
        "overlap_checks_builder": overlap,
        "outputs": {
            "math_train_1600.jsonl": {
                "path": p_train,
                "rows": len(train_rows),
                "sha256": sha256_file(p_train),
                "keys": list(train_rows[0].keys()),
            },
            "math_heldout500.jsonl": {
                "path": p_held,
                "rows": len(held_rows),
                "sha256": sha256_file(p_held),
                "keys": list(held_rows[0].keys()),
            },
            "math500.jsonl": {
                "path": p_m500,
                "rows": len(m500),
                "sha256": sha256_file(p_m500),
                "copied_from": src["minimal_math500"],
                "identical_to_source": sha256_file(p_m500) == sources["minimal_math500"]["sha256"],
            },
        },
    }
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(
        json.dumps(
            {
                "train_funnel": funnel,
                "heldout_funnel": hfun,
                "excl": excl,
                "totals": totals,
                "overlap": overlap,
                "checks": checks,
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
