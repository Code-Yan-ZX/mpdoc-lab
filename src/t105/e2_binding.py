"""T105 E2: binding identifiability with complete values.

Values are fully observed; only the evidence that identifies *which* artifacts the
question refers to is hidden. For each operation we vary:

  full         header and row labels observed
  header_only  row labels hidden
  labels_only  header hidden
  none         both hidden

The candidate binding set is enumerated from the table's own vocabulary (exact,
normalized matching). We measure whether the binding is unique, whether the gold answer
is in the resulting answer set, and how large the ambiguity is. This isolates binding
from value sensitivity: any error here is a binding error.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from src.t105.common import OPS, instantiate, iter_instances, same_answer  # noqa: E402

OUT = Path("research/results/T105")
CONDITIONS = ("full", "header_only", "labels_only", "none")
BINDING_OPS = ("lookup", "diff", "ratio", "compare", "max", "top2diff", "sum", "mean", "count")
MAX_ANSWER_SET = 200000


def norm(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def table_groups(limit=None, min_values=8):
    groups = []
    current_key = None
    current = []
    n = 0
    for inst in iter_instances(min_values=min_values):
        n += 1
        key = (inst.doc_id, inst.table_idx)
        if key != current_key:
            if current:
                groups.append(current)
            current = []
            current_key = key
        current.append(inst)
        if limit is not None and n >= limit:
            break
    if current:
        groups.append(current)
    return groups, n


def enumerations(columns, target, op, condition, named_rows):
    """Return (candidate_columns, candidate_row_sets, answer_set)."""
    if condition in ("full", "labels_only"):
        header_key = norm(target.header) or f"column {target.column_idx}"
        cand_cols = [c for c in columns if (norm(c.header) or f"column {c.column_idx}") == header_key]
        if not cand_cols:
            cand_cols = [target]
    else:
        cand_cols = list(columns)

    if condition in ("full", "header_only"):
        labels = {r: norm(target.labels.get(r, "")) for r in target.rows}
        row_sets = []
        for named in named_rows:
            wanted = labels.get(named, "")
            matches = [r for r in target.rows if labels.get(r, "") == wanted and wanted]
            row_sets.append(matches)
    else:
        row_sets = [list(target.rows) for _ in named_rows]

    return cand_cols, row_sets


def gold_for(target, op, query):
    if op in ("max", "top2diff", "sum", "mean", "count"):
        return query.gold
    if op == "compare":
        a, b = query.support
        return 0 if target.values[a] > target.values[b] else 1
    return query.gold


def answer_set_for(columns, target, op, condition):
    if not norm(target.header):
        return set(), 0, None, {}
    try:
        query = instantiate(target, op)
    except Exception:
        return set(), 0, None, {}
    named_rows = list(query.support)
    if op in ("lookup", "diff", "ratio", "compare"):
        if any(not norm(target.labels.get(r, "")) for r in named_rows):
            return set(), 0, None, {}
    label_freq = defaultdict(int)
    for r in target.rows:
        label_freq[norm(target.labels.get(r, ""))] += 1
    header_freq = defaultdict(int)
    for c in columns:
        header_freq[norm(c.header)] += 1
    meta = {
        "label_unique": int(all(label_freq[norm(target.labels.get(r, ""))] == 1
                                for r in named_rows)),
        "header_unique": int(header_freq[norm(target.header)] == 1),
        "label_freq_max": max((label_freq[norm(target.labels.get(r, ""))] for r in named_rows),
                              default=0),
        "n_columns": len(columns),
        "n_rows": len(target.rows),
    }
    cand_cols, row_sets = enumerations(columns, target, op, condition, named_rows)
    answers = set()
    count = 0
    if op in ("max", "top2diff", "sum", "mean", "count"):
        for col in cand_cols:
            vals = list(col.values.values())
            if not vals:
                continue
            if op == "max":
                answers.add(round(max(vals), 9))
            elif op == "top2diff":
                if len(vals) >= 2:
                    s = sorted(vals, reverse=True)
                    answers.add(round(s[0] - s[1], 9))
            elif op == "sum":
                answers.add(round(sum(vals), 9))
            elif op == "mean":
                answers.add(round(sum(vals) / len(vals), 9))
            elif op == "count":
                answers.add(len(vals))
            count += 1
            if len(answers) > MAX_ANSWER_SET:
                break
        return answers, count, gold_for(target, op, query), meta
    # Support-local operations: the target rows are named. Enumerate the candidate
    # bindings for each named row independently.
    if op == "lookup":
        for col in cand_cols[:200]:
            for r in row_sets[0][:200]:
                if r in col.values:
                    answers.add(round(col.values[r], 9))
                count += 1
        return answers, count, gold_for(target, op, query), meta
    # diff / ratio / compare need two distinct rows.
    for col in cand_cols[:100]:
        for r1 in row_sets[0][:100]:
            for r2 in row_sets[1][:100]:
                if r1 == r2 or r1 not in col.values or r2 not in col.values:
                    continue
                if op == "diff":
                    answers.add(round(col.values[r1] - col.values[r2], 9))
                elif op == "ratio":
                    if col.values[r2] != 0:
                        answers.add(round(col.values[r1] / col.values[r2], 9))
                else:
                    answers.add(0 if col.values[r1] > col.values[r2] else 1)
                count += 1
                if len(answers) > MAX_ANSWER_SET:
                    return answers, count, gold_for(target, op, query), meta
    return answers, count, gold_for(target, op, query), meta


def run(limit=None, min_values=8, max_tables=2000):
    OUT.mkdir(parents=True, exist_ok=True)
    groups, n_inst = table_groups(limit=limit, min_values=min_values)
    started = time.time()
    rows = []
    for gi, columns in enumerate(groups):
        if gi >= max_tables:
            break
        for target in columns:
            for op in BINDING_OPS:
                for condition in CONDITIONS:
                    answers, count, gold, meta = answer_set_for(columns, target, op, condition)
                    if not answers:
                        continue
                    if gold is None:
                        continue
                    gold_round = round(gold, 9)
                    rows.append({
                        "doc": target.doc_id, "op": op, "condition": condition,
                        "n_candidates": count, "answer_set": len(answers),
                        "unique": int(len(answers) == 1),
                        "contains_gold": int(gold_round in answers),
                        "singleton_correct": int(len(answers) == 1 and gold_round in answers),
                        **meta,
                    })
        if gi % 200 == 0:
            print(f"tables={gi} rows={len(rows)} elapsed={time.time()-started:.1f}s", flush=True)
    with (OUT / "e2_binding.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    summary = summarize(rows, n_inst, len(groups), time.time() - started)
    (OUT / "e2_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["by_operation"], indent=2))


def summarize(rows, n_inst, n_tables, elapsed):
    by_op = {}
    for op in BINDING_OPS:
        entry = {}
        for condition in CONDITIONS:
            sub = [r for r in rows if r["op"] == op and r["condition"] == condition]
            if not sub:
                continue
            entry[condition] = {
                "n": len(sub),
                "unique": round(float(np.mean([r["unique"] for r in sub])), 4),
                "contains_gold": round(float(np.mean([r["contains_gold"] for r in sub])), 4),
                "singleton_correct": round(float(np.mean([r["singleton_correct"] for r in sub])), 4),
                "mean_answer_set": round(float(np.mean([r["answer_set"] for r in sub])), 2),
                "mean_candidates": round(float(np.mean([r["n_candidates"] for r in sub])), 2),
                "label_unique_rate": round(float(np.mean([r.get("label_unique", 1) for r in sub])), 4),
                "header_unique_rate": round(float(np.mean([r.get("header_unique", 1) for r in sub])), 4),
                "unique_given_both_unique": round(float(np.mean(
                    [r["unique"] for r in sub
                     if r.get("label_unique", 1) == 1 and r.get("header_unique", 1) == 1])), 4)
                if any(r.get("label_unique", 1) == 1 and r.get("header_unique", 1) == 1 for r in sub)
                else None,
            }
        by_op[op] = entry
    return {"experiment": "T105 E2 binding identifiability", "instances": n_inst,
            "tables": n_tables, "elapsed_sec": round(elapsed, 1),
            "conditions": list(CONDITIONS), "by_operation": by_op}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--min-values", type=int, default=8)
    parser.add_argument("--max-tables", type=int, default=2000)
    args = parser.parse_args()
    run(limit=args.limit, min_values=args.min_values, max_tables=args.max_tables)


if __name__ == "__main__":
    main()