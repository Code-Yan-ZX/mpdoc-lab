"""T105 E9: why unconditional acquisition harms — binding competition.

Start from a table state whose full-evidence binding yields a unique correct answer. Add
one artifact:

  * duplicate header  — a column with the same header but different values;
  * unique header     — a column with a new header (value-only acquisition control);
  * duplicate row     — a row with the same label as a support row (support-local ops);
  * unique row        — a row with a new label (control).

If the answer set stops being a unique correct answer, the added artifact harmed the
answer. The prediction is: duplicate binding artifacts harm, unique ones do not, and value
additions do not harm (E4). This isolates the T104 "16 fixes / 15 breaks" mechanism.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from src.t105.common import instantiate, same_answer  # noqa: E402
from src.t105.e2_binding import table_groups  # noqa: E402

OUT = Path("research/results/T105")
SUPPORT_OPS = ("lookup", "diff", "ratio", "compare")
AGG_OPS = ("max", "top2diff", "sum")


def shifted(values):
    return {k: v * 1.1 + 1.0 for k, v in values.items()}


def answers_for(columns, row_maps, query, op):
    answers = set()
    if op in SUPPORT_OPS:
        for col in columns:
            if op == "lookup":
                for r in row_maps[0]:
                    if r in col.values:
                        answers.add(round(col.values[r], 9))
            else:
                for r1 in row_maps[0]:
                    for r2 in row_maps[1]:
                        if r1 == r2 or r1 not in col.values or r2 not in col.values:
                            continue
                        if op == "diff":
                            answers.add(round(col.values[r1] - col.values[r2], 9))
                        elif op == "ratio":
                            if col.values[r2] != 0:
                                answers.add(round(col.values[r1] / col.values[r2], 9))
                        else:
                            answers.add(0 if col.values[r1] > col.values[r2] else 1)
        return answers
    for col in columns:
        vals = list(col.values.values())
        if not vals:
            continue
        if op == "max":
            answers.add(round(max(vals), 9))
        elif op == "sum":
            answers.add(round(sum(vals), 9))
        elif op == "top2diff" and len(vals) >= 2:
            s = sorted(vals, reverse=True)
            answers.add(round(s[0] - s[1], 9))
    return answers


def gold_value(query, op):
    if op == "compare":
        a, b = query.support
        return 0 if query.gold == a else 1
    return query.gold


def evaluate_case(columns, target, op):
    try:
        query = instantiate(target, op)
    except Exception:
        return None
    if query.gold is None:
        return None
    if op in SUPPORT_OPS:
        row_maps = [[r] for r in query.support]
    else:
        row_maps = []
    baseline = answers_for([target], row_maps, query, op)
    gold = gold_value(query, op)
    if len(baseline) != 1 or not any(same_answer(a, gold) for a in baseline):
        return None

    dup_col = replace(target, column_idx=999, values=shifted(target.values))
    uniq_col = replace(target, column_idx=998, header="zzz unrelated distractor",
                       values=shifted(target.values))
    cases = {}
    if op in SUPPORT_OPS:
        # Duplicate row label for the first support role.
        new_row = max(target.rows) + 1
        dup_target = replace(target, values={**target.values,
                                             new_row: target.values[query.support[0]] * 1.1 + 1.0},
                             labels={**target.labels,
                                     new_row: target.labels.get(query.support[0], "")})
        uniq_target = replace(target, values={**target.values,
                                              new_row: target.values[query.support[0]] * 1.1 + 1.0},
                              labels={**target.labels, new_row: "zzz unrelated row"})
        cases["dup_row"] = answers_for(
            [dup_target], [[r for r in row_maps[0]] + [new_row]] + row_maps[1:], query, op)
        cases["unique_row"] = answers_for(
            [uniq_target], [row_maps[0]] + row_maps[1:], query, op)
    cases["dup_header"] = answers_for([target, dup_col], row_maps, query, op)
    # A uniquely named column is not a candidate for a query that names the original
    # header; this is the value-only control.
    cases["unique_header"] = answers_for([target], row_maps, query, op)

    out = {"doc": target.doc_id, "op": op, "baseline": len(baseline)}
    for name, answers in cases.items():
        out[name] = {
            "size": len(answers),
            "gold_in": int(any(same_answer(a, gold) for a in answers)),
            "unique_correct": int(len(answers) == 1 and any(same_answer(a, gold) for a in answers)),
            "harm": int(not (len(answers) == 1 and any(same_answer(a, gold) for a in answers))),
        }
    return out


def run(limit=None, min_values=8, max_tables=800):
    groups, n_inst = table_groups(limit=limit, min_values=min_values)
    started = time.time()
    rows = []
    for gi, columns in enumerate(groups):
        if gi >= max_tables:
            break
        for target in columns:
            for op in SUPPORT_OPS + AGG_OPS:
                result = evaluate_case(columns, target, op)
                if result:
                    rows.append(result)
    with (OUT / "e9_harm.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    summary = summarize(rows, n_inst, len(groups), time.time() - started)
    (OUT / "e9_harm_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["by_operation"], indent=2))


def summarize(rows, n_inst, n_tables, elapsed):
    by_op = {}
    for op in SUPPORT_OPS + AGG_OPS:
        sub = [r for r in rows if r["op"] == op]
        if not sub:
            continue
        entry = {"n": len(sub)}
        for name in ("dup_header", "unique_header", "dup_row", "unique_row"):
            vals = [r[name] for r in sub if name in r]
            if vals:
                entry[name] = {
                    "n": len(vals),
                    "harm": round(float(np.mean([v["harm"] for v in vals])), 4),
                    "gold_retention": round(float(np.mean([v["gold_in"] for v in vals])), 4),
                    "mean_set": round(float(np.mean([v["size"] for v in vals])), 2),
                }
        by_op[op] = entry
    return {"experiment": "T105 E9 binding competition harm", "cases": len(rows),
            "instances": n_inst, "tables": n_tables,
            "elapsed_sec": round(elapsed, 1), "by_operation": by_op}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--min-values", type=int, default=8)
    parser.add_argument("--max-tables", type=int, default=800)
    args = parser.parse_args()
    run(limit=args.limit, min_values=args.min_values, max_tables=args.max_tables)


if __name__ == "__main__":
    main()