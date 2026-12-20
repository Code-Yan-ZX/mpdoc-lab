"""T105 natural-result statistics: document-clustered bootstrap intervals.

The natural families are small and clustered by document. This script recomputes the
headline accuracies from the committed T104 per-question files and reports 95% intervals
from resampling documents (not questions).
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path("research/results/T104")
OUT = Path("research/results/T105")


def correct(value, answer):
    if value is None:
        return 0
    try:
        gold = float(str(answer).replace(",", ""))
        pred = float(value)
        return int(abs(pred - gold) <= max(1e-6, 1e-4 * abs(gold)))
    except Exception:
        return 0


def cluster_ci(items, draws=5000, seed=0):
    """items: list of (doc, success)."""
    by_doc = defaultdict(lambda: [0, 0])
    for doc, ok in items:
        by_doc[doc][0] += ok
        by_doc[doc][1] += 1
    docs = sorted(by_doc)
    rng = random.Random(seed)
    rates = []
    for _ in range(draws):
        sample = [rng.choice(docs) for _ in docs]
        s = sum(by_doc[d][0] for d in sample)
        n = sum(by_doc[d][1] for d in sample)
        if n:
            rates.append(s / n)
    rates.sort()
    return {
        "n": sum(v[1] for v in by_doc.values()),
        "correct": sum(v[0] for v in by_doc.values()),
        "docs": len(docs),
        "rate": round(sum(v[0] for v in by_doc.values()) /
                      max(1, sum(v[1] for v in by_doc.values())), 4),
        "ci95": [round(rates[int(0.025 * (len(rates) - 1))], 4),
                 round(rates[int(0.975 * (len(rates) - 1))], 4)] if rates else None,
    }


def load(name):
    path = ROOT / name
    return json.load(open(path)) if path.exists() else []


def main():
    files = {
        "order_stat_extremes": "pubtables_extremes.json",
        "order_stat_top2": "pubtables_top2_full.json",
        "sums_policy40": "pubtables_sum_policy40.json",
        "row_cell_potatr": "pubtables_cell_full.json",
        "row_cell_gold": "pubtables_gold_cell.json",
    }
    result = {}
    for name, filename in files.items():
        rows = load(filename)
        items = [(r.get("doc_id", "?"), correct(r.get("value"), r.get("answer")))
                 for r in rows]
        answered = [x for x in items if any(r.get("value") is not None
                                            for r in rows if r.get("doc_id") == x[0])]
        result[name] = {
            "file": filename,
            "all": cluster_ci(items),
            "answered": sum(1 for r in rows if r.get("value") is not None),
            "n": len(rows),
        }
    (OUT / "natural_stats.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()