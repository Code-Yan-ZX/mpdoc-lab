"""T105 paired natural comparisons with document-clustered intervals.

Merges the method and VLM outputs on the same questions (order statistics, row-cell, sums,
financial ratios) and reports paired accuracy differences, document-clustered 95%
intervals, and exact McNemar p-values. This is a statistics task over committed outputs;
no model calls.
"""
from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path("research/results/T104")
OUT = Path("research/results/T105")


def num(value):
    if value is None:
        return None
    text = str(value).replace(",", "").replace("$", "").replace("%", "").strip()
    try:
        return float(text)
    except Exception:
        return None


def correct(value, gold):
    a, b = num(value), num(gold)
    if a is None or b is None:
        return 0
    text = str(gold).strip().rstrip("%").replace("$", "").replace(",", "")
    decimals = len(text.split(".")[1]) if "." in text else 0
    tol = 0.5 * (10 ** -decimals) + 1e-9
    return int(abs(a - b) <= tol)


def paired(rows, draws=5000, seed=0):
    """rows: list of dicts with doc, method, vlm (0/1)."""
    n = len(rows)
    if not n:
        return None
    b = sum(1 for r in rows if r["method"] and not r["vlm"])
    c = sum(1 for r in rows if r["vlm"] and not r["method"])
    # Exact McNemar (two-sided binomial).
    if b + c:
        k = min(b, c)
        p = sum(math.comb(b + c, i) for i in range(k + 1)) / (2 ** (b + c)) * 2
        p = min(1.0, p)
    else:
        p = 1.0
    by_doc = defaultdict(list)
    for r in rows:
        by_doc[r["doc"]].append(r["method"] - r["vlm"])
    docs = sorted(by_doc)
    rng = random.Random(seed)
    diffs = []
    for _ in range(draws):
        sample = [rng.choice(docs) for _ in docs]
        vals = [v for d in sample for v in by_doc[d]]
        if vals:
            diffs.append(sum(vals) / len(vals))
    diffs.sort()
    return {
        "n": n, "docs": len(docs),
        "method_acc": round(sum(r["method"] for r in rows) / n, 4),
        "vlm_acc": round(sum(r["vlm"] for r in rows) / n, 4),
        "diff": round((sum(r["method"] for r in rows) - sum(r["vlm"] for r in rows)) / n, 4),
        "diff_ci95": [round(diffs[int(0.025 * (len(diffs) - 1))], 4),
                      round(diffs[int(0.975 * (len(diffs) - 1))], 4)] if diffs else None,
        "mcnemar_b": b, "mcnemar_c": c, "mcnemar_p": round(p, 5),
    }


def load(name):
    path = ROOT / name
    return json.load(open(path)) if path.exists() else []


def build_order():
    method = {r["qid"]: r for r in load("pubtables_extremes.json")}
    vlm = {r["qid"]: r for r in [json.loads(l) for l in
                                 open(ROOT / "pubtables_vlm_paired.jsonl")]}
    rows = []
    for qid, m in method.items():
        v = vlm.get(qid)
        if not v:
            continue
        rows.append({"doc": m["doc_id"], "method": correct(m.get("value"), m.get("answer")),
                     "vlm": correct((v.get("parsed") or {}).get("answer"), m.get("answer"))})
    return rows


def build_rowcell():
    method = {r["qid"]: r for r in load("pubtables_cell_full.json")}
    vlm = {r["qid"]: r for r in [json.loads(l) for l in
                                 open(ROOT / "pubtables_vlm_sets.jsonl")]}
    rows = []
    for qid, m in method.items():
        v = vlm.get(qid)
        if not v:
            continue
        rows.append({"doc": m["doc_id"], "method": correct(m.get("value"), m.get("answer")),
                     "vlm": correct((v.get("parsed") or {}).get("answer"), m.get("answer"))})
    return rows


def build_financial():
    method = {r["question"]: r for r in load("fin_auto_dev.json")}
    vlm = {r["question"]: r for r in [json.loads(l) for l in
                                      open(ROOT / "fin_base2_gpt6luna.jsonl")]}
    rows = []
    for q, m in method.items():
        v = vlm.get(q)
        if not v:
            continue
        rows.append({"doc": m["doc_id"], "method": correct(m.get("value"), v.get("ground_truth")),
                     "vlm": int(v.get("score") or 0)})
    return rows


def main():
    result = {
        "order_stat": paired(build_order()),
        "row_cell": paired(build_rowcell()),
        "financial_top2": paired(build_financial()),
    }
    (OUT / "natural_paired.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()