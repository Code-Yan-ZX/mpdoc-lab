"""T105 E23: natural order-stat and sum families on the gold PubTables-v2 table grids.

Every PubTables-QA document is in the local PubTables-v2 corpus with full `grid_con` tables.
This experiment selects the question's column from the gold grid and computes the operation,
giving a **table-structure ceiling** for the natural tasks (no PDF pagination, no parser).

It answers two questions:
  1. are the natural order-stat/sum tasks internally consistent? (gold structure -> gold
     answer?)
  2. how much of the T104 natural number is table extraction/version, not reasoning?
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, ".")
from src.t105.common import parse_number  # noqa: E402

ROOT = Path("research/results/T104")
OUT = Path("research/results/T105")
CORPUS = Path("/DataDisk2/yzx/doct/artifacts/T079/corpus/pubtablesv2/Full Documents")
STOP = set("the a an of in on for to and or is are was were what which how many much "
           "according table column row value values total all under".split())


def toks(text):
    return {w for w in re.findall(r"[a-z0-9]+", str(text).lower())
            if len(w) > 1 and w not in STOP}


def header_score(header, question):
    ht, qt = toks(header), toks(question)
    if not ht or not qt:
        return 0.0
    overlap = len(ht & qt) / len(ht)
    if str(header).lower() in question.lower() or question.lower() in str(header).lower():
        overlap = max(overlap, 0.9)
    return overlap


def tables_for(doc):
    for split in ("test", "val"):
        path = CORPUS / split / "tables" / f"{doc}_tables.json"
        if path.exists():
            return json.load(open(path))
    return []


def column_values(table, question):
    grid = table.get("grid_con") or []
    if len(grid) < 2:
        return None, None, 0.0
    header = grid[0]
    best = (0.0, None)
    for ci, cell in enumerate(header):
        score = header_score(cell, question)
        if score > best[0]:
            best = (score, ci)
    if best[1] is None or best[0] < 0.5:
        return None, None, best[0]
    ci = best[1]
    values = []
    for row in grid[1:]:
        if ci < len(row):
            value = parse_number(row[ci])
            if value is not None:
                values.append(value)
    return values, str(header[ci]), best[0]


def main():
    order = json.load(open(ROOT / "pubtables_extremes.json"))
    sums = json.load(open(ROOT / "pubtables_sum_policy40.json"))
    result = {"order_stat": [], "sum": []}
    for family, rows in (("order_stat", order), ("sum", sums)):
        for row in rows:
            doc = row["qid"].split("__")[0]
            best = None
            for table in tables_for(doc):
                values, header, score = column_values(table, row["question"])
                if not values:
                    continue
                if best is None or score > best[0]:
                    best = (score, values, header)
            if best is None:
                result[family].append({"qid": row["qid"], "gold": row["answer"],
                                       "value": None, "answer": None, "header": None,
                                       "n_values": 0})
                continue
            _, values, header = best
            op = row.get("op") or ""
            value = None
            if family == "order_stat":
                ordered = sorted(values, reverse=True)
                if len(ordered) >= 2:
                    if op == "max_minus_second":
                        value = ordered[0] - ordered[1]
                    elif op == "max_div_second":
                        value = ordered[0] / ordered[1] if ordered[1] else None
                    elif op == "max_minus_min":
                        value = ordered[0] - ordered[-1]
            else:
                value = sum(values)
            result[family].append({"qid": row["qid"], "gold": row["answer"],
                                   "value": value, "answer": row.get("answer"),
                                   "header": header, "n_values": len(values)})

    def correct(value, gold):
        try:
            return value is not None and abs(float(value) - float(
                str(gold).replace(",", ""))) <= max(1e-6, 1e-4 * abs(float(gold)))
        except Exception:
            return False

    summary = {}
    for family, rows in result.items():
        answered = [r for r in rows if r["value"] is not None]
        ok = [r for r in answered if correct(r["value"], r["gold"])]
        summary[family] = {
            "n": len(rows), "answered": len(answered), "correct": len(ok),
            "accuracy": round(len(ok) / len(rows), 4) if rows else None,
            "precision": round(len(ok) / len(answered), 4) if answered else None,
        }
    (OUT / "e23_gold_grid.json").write_text(json.dumps(
        {"summary": summary, "rows": result}, indent=1) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()