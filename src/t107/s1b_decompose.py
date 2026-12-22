"""T107 S1b: decompose binding failures on the gold-grid benchmark (from S1 rows).

Categories (mutually exclusive, first match):
  A_candidate_not_top10 : not all gold cells are in the BM25 top-10 (retrieval / mapping)
  B_column_wrong        : all gold in top-10, but the top-1 column (or column coverage) is wrong
  D_solved_independent  : independent top-n already equals the gold set
  C_rows_recoverable    : column right; oracle-column top-n recovers, independent does not
  E_rows_not_recoverable: column right; even oracle-column top-n does not recover

Run: python -m src.t107.s1b_decompose
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

ROOT = Path("research/results/T107")


def main():
    rows = [json.loads(line) for line in open(ROOT / "s1_binding_rows.jsonl")]
    rows = [r for r in rows if r.get("clean")]
    cats = collections.Counter()
    by_case = collections.defaultdict(collections.Counter)
    for r in rows:
        gold = set(map(tuple, r["gold"]))
        gold_cols = {(t, c) for t, _, c in gold}
        top = r["top_cells"]
        top1 = (top[0]["t"], top[0]["c"]) if top else None
        top10 = [(c["t"], c["c"]) for c in top[:10]]
        single_col = len(gold_cols) == 1
        contain10 = bool(r["contain"]["10"])
        col_ok = (top1 in gold_cols) if single_col else (gold_cols <= set(top10))
        if not contain10:
            cat = "A_candidate_not_top10"
        elif not col_ok:
            cat = "B_column_wrong"
        elif r["independent_exact"]:
            cat = "D_solved_independent"
        elif r["oracle_column_exact"]:
            cat = "C_rows_recoverable"
        else:
            cat = "E_rows_not_recoverable"
        cats[cat] += 1
        by_case[r["case_name"]][cat] += 1
    out = {
        "n": len(rows),
        "categories": dict(cats),
        "by_case": {k: dict(v) for k, v in by_case.items()},
        "note": ("D is already solved independently. C is the upper bound on what a "
                 "joint/consistent selector over top-10 candidates can recover. A is "
                 "candidate retrieval / semantic mapping, not combination."),
    }
    (ROOT / "s1b_decomposition.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(out["categories"], indent=1))
    for case, c in sorted(by_case.items(), key=lambda kv: -sum(kv[1].values())):
        print(f"{sum(c.values()):4d} {dict(c)}  {case}")


if __name__ == "__main__":
    main()