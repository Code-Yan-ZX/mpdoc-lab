"""T107 S2: decoy-controlled joint binding benchmark (dev, single-column gold).

For each clean question whose gold cells share one (table, column):
  * build a candidate pool P = gold cells + role-swapped decoys
      - row decoys: other rows in the gold column,
      - column decoys: the gold rows in other columns (same header group first),
      - table decoys: cells in other tables of the same document;
  * candidate recall is 100% by construction (gold cells are in P);
  * independent baseline: top-n cells by BM25 over P (n = gold size);
  * joint baseline: best (table,column)-consistent top-n subset of P.

The only difference between independent and joint is the structural consistency constraint.
If H1 (combinatorial binding) holds, independent selections should often mix columns/rows
inconsistently and the joint selector should recover them.

Run: python -m src.t107.s2_decoy_binding
"""
from __future__ import annotations

import collections
import json
import math
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, ".")

from src.t105.common import parse_number  # noqa: E402
from src.t107.s1_binding_benchmark import (  # noqa: E402
    cell_universe, bm25_scores, ordered, tables_for, toks,
)

T107 = Path("research/results/T107")


def cell_lookup(tables):
    lookup = {}
    for cell in cell_universe(tables):
        lookup[(cell["t"], cell["r"], cell["c"])] = cell
    return lookup


def build_pool(row, tables, lookup, k_row=3, k_col=3, k_table=2):
    gold = set(map(tuple, row["gold"])) & set(lookup)
    gold_cols = {(t, c) for t, _, c in gold}
    gold_rows = {(t, r) for t, r, _ in gold}
    gold_tables = {t for t, _, _ in gold}
    score_all = bm25_scores(row["question"], list(lookup.values()))
    score_map = {(c["t"], c["r"], c["c"]): c["score"] for c in score_all}
    pool = set(gold)
    # row decoys: same (table,column), other rows, highest independent score
    for t, c in gold_cols:
        same_col = [k for k in lookup if k[0] == t and k[2] == c and k not in gold]
        same_col.sort(key=lambda k: -score_map.get(k, 0.0))
        pool |= set(same_col[:k_row])
    # column decoys: same (table,row), other columns, prefer same header group token
    for t, r in gold_rows:
        same_row = [k for k in lookup if k[0] == t and k[1] == r and k not in gold]
        def col_bonus(k):
            g = lookup[k]
            gc = lookup.get((t, r, next(iter({cc for tt, _, cc in gold if tt == t}), 0)))
            share = len(set(toks(g["col_key"])) & set(toks(gc["col_key"]))) if gc else 0
            return -(score_map.get(k, 0.0) + 0.5 * share)
        same_row.sort(key=col_bonus)
        pool |= set(same_row[:k_col])
    # table decoys: other tables, hardest text match
    for k in list(gold):
        g = lookup[k]
        others = [j for j in lookup if j[0] not in gold_tables]
        others.sort(key=lambda j: -score_map.get(j, 0.0))
        pool |= set(others[:k_table])
    pool = {k for k in pool if k in lookup}
    # Header-row cells are labels, not data evidence; exclude them unless they are gold.
    pool = {k for k in pool if k in gold or not lookup[k].get("is_header")}
    return pool, score_map


def pool_scores(question, pool, lookup):
    cells = [dict(lookup[k]) for k in sorted(pool)]
    return bm25_scores(question, cells)


def independent_top(cells, n):
    return {(c["t"], c["r"], c["c"]) for c in ordered(cells)[:n]}


def joint_top(cells, n):
    by_col = collections.defaultdict(list)
    for cell in cells:
        by_col[(cell["t"], cell["c"])].append(cell)
    best = None
    for key, group in by_col.items():
        chosen = ordered(group)[:n]
        set_ = {(c["t"], c["r"], c["c"]) for c in chosen}
        if len(set_) < n:
            continue  # need n distinct cells in this column
        value = sum(c["score"] for c in chosen)
        # prefer distinct rows, then higher score, then the first column
        cand = (len({c["r"] for c in chosen}) == n, value, key)
        if best is None or cand > best[0]:
            best = (cand, set_)
    return best[1] if best else set()


def consistent(cells_set):
    if not cells_set:
        return False
    cols = {(t, c) for t, _, c in cells_set}
    rows = {(t, r) for t, r, _ in cells_set}
    return len(cols) == 1 and len(rows) == len(cells_set)


def main():
    split = json.load(open(T107 / "split.json"))
    dev = set(split["dev_docs"])
    rows = [json.loads(line) for line in open(T107 / "s1_binding_rows.jsonl")]
    rows = [r for r in rows if r.get("clean") and r["doc"] in dev and r["single_column"]]
    rows = [r for r in rows if r["n_gold"] <= 12]
    cache = {}
    out = []
    for row in rows:
        if row["doc"] not in cache:
            tables = tables_for(row["doc"])
            cache[row["doc"]] = (tables, cell_lookup(tables))
        tables, lookup = cache[row["doc"]]
        pool, _ = build_pool(row, tables, lookup)
        cells = pool_scores(row["question"], pool, lookup)
        gold = set(map(tuple, row["gold"]))
        n = len(gold)
        indep = independent_top(cells, n)
        joint = joint_top(cells, n)
        out.append({
            "qid": row["qid"], "doc": row["doc"], "case_name": row["case_name"],
            "n_gold": n, "pool_size": len(pool), "gold_in_pool": len(gold & pool),
            "independent_exact": indep == gold, "joint_exact": joint == gold,
            "independent_consistent": consistent(indep),
            "joint_consistent": consistent(joint),
            "independent_inconsistent_error": (indep != gold) and not consistent(indep),
            "gold": sorted(gold), "independent": sorted(indep), "joint": sorted(joint),
        })
    with (T107 / "s2_decoy_rows.jsonl").open("w") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "n": len(out),
        "gold_in_pool": sum(1 for r in out if r["gold_in_pool"] == r["n_gold"]),
        "independent_exact": sum(r["independent_exact"] for r in out),
        "joint_exact": sum(r["joint_exact"] for r in out),
        "independent_consistent": sum(r["independent_consistent"] for r in out),
        "independent_inconsistent_error": sum(
            r["independent_inconsistent_error"] for r in out),
        "joint_saves": sum(
            1 for r in out if r["joint_exact"] and not r["independent_exact"]),
        "joint_hurts": sum(
            1 for r in out if r["independent_exact"] and not r["joint_exact"]),
        "by_case": {},
    }
    for case, group in collections.Counter(r["case_name"] for r in out).items():
        sub = [r for r in out if r["case_name"] == case]
        summary["by_case"][case] = {
            "n": len(sub),
            "independent_exact": sum(r["independent_exact"] for r in sub),
            "joint_exact": sum(r["joint_exact"] for r in sub),
            "independent_inconsistent_error": sum(
                r["independent_inconsistent_error"] for r in sub),
        }
    (T107 / "s2_decoy_summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()