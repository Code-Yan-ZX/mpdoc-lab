"""T105 E35: decision value vs relevance, necessity and sufficiency on natural columns.

The four quantities this experiment separates:

  relevance   R(x): association between the artifact and the question (retrieval).
  necessity   N(x): x belongs to the operation's typed support.
  sufficiency S(O): the observed set O determines the answer (a certificate).
  decision value V(x|O): acquiring x can change the *answer* from the current state.

For an operation with a feasible value range [l_x, u_x] for an unobserved cell, V is
computable without reading the cell:

  max        V=1 iff u_x > max(observed)          (a larger value can replace the max)
  top2diff   V=1 iff u_x > second_max(observed)
  sum/mean   V=1 iff u_x > l_x                    (any nonzero range changes the mass)
  lookup/diff/ratio/compare: only the named support cells have V>0

The experiment asks which bound makes V sound on **natural** columns:

  none       u=inf                -> V=necessity (no pruning)
  empirical  u=max(observed)      -> heuristic; can be unsound for the hidden max
  oracle     u=max(true column)   -> sound by definition (upper bound on this column)
  domain     u=cap from units     -> sound only if the cap is a real constraint

For sum/mean the criterion promises no pruning, which is the irreducible regime. For
order statistics the gap between empirical and sound bounds is the decision-relevant
frontier: how much of the necessary support can be skipped without missing a change.

Outputs: research/results/T105/e35_decision_value.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from src.t105.e23_gold_grid import column_values, tables_for  # noqa: E402

ROOT = Path("research/results/T104")
OUT = Path("research/results/T105")


def operation(op, values):
    if not values:
        return None
    if op == "max":
        return max(values)
    if op == "sum":
        return sum(values)
    if op == "mean":
        return sum(values) / len(values)
    if op == "top2":
        ordered = sorted(values, reverse=True)
        return ordered[0] - ordered[1] if len(ordered) >= 2 else None
    if op == "top2ratio":
        ordered = sorted(values, reverse=True)
        return ordered[0] / ordered[1] if len(ordered) >= 2 and ordered[1] else None
    if op == "range":
        return max(values) - min(values) if len(values) >= 2 else None
    raise ValueError(op)


def same(a, b):
    if a is None or b is None:
        return False
    return abs(float(a) - float(b)) <= max(1e-9, 1e-6 * max(1.0, abs(float(a)), abs(float(b))))


def infer_domain(header, question, values):
    """Return a sound upper cap when the units/format imply one, else None."""
    text = f"{header} {question}".lower()
    if any(tok in text for tok in ("%", "percent", "proportion", "rate", "fraction")):
        if values and max(values) <= 1.0 and min(values) >= 0.0:
            return 1.0
        return 100.0
    if "year" in text:
        return 2100.0
    if values and all(v == int(v) for v in values) and min(values) >= 0:
        # Counts have no finite cap; a nonnegative lower bound only.
        return None
    if values and 0.0 <= min(values) and max(values) <= 1.0:
        return 1.0
    return None


def bound_for(policy, others, true_values, domain_cap):
    lo = min(others) if others else 0.0
    hi = max(others) if others else None
    if policy == "none":
        return -math.inf, math.inf
    if policy == "empirical":
        return lo, hi
    if policy == "empirical10":
        span = (hi - lo) if hi is not None else 0.0
        return lo - 0.1 * span, hi + 0.1 * span
    if policy == "oracle":
        return min(true_values), max(true_values)
    if policy == "domain":
        if domain_cap is None:
            return -math.inf, math.inf
        return (0.0 if min(true_values) >= 0 else -domain_cap), domain_cap
    raise ValueError(policy)


def influential(op, observed, lo, hi):
    """Sound possible-influence test for one unobserved cell given a feasible range."""
    if lo is None or hi is None or lo > hi:
        return False
    if op == "max":
        return hi > max(observed)
    if op in ("top2", "top2ratio"):
        ordered = sorted(observed, reverse=True)
        return len(ordered) < 2 or hi > ordered[1]
    if op == "range":
        return len(observed) < 2 or hi > max(observed) or lo < min(observed)
    if op in ("sum", "mean"):
        return hi > lo
    raise ValueError(op)


def main():
    order = json.load(open(ROOT / "pubtables_extremes.json"))
    sums = json.load(open(ROOT / "pubtables_sum_policy40.json"))
    families = [("order", order), ("sum", sums)]
    policies = ["none", "empirical", "empirical10", "oracle", "domain"]
    records = []
    for family, rows in families:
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
                continue
            _, values, header = best
            raw = row.get("op")
            if family == "sum":
                op = "sum"
            elif raw == "max_minus_second":
                op = "top2"
            elif raw == "max_div_second":
                op = "top2ratio"
            elif raw == "max_minus_min":
                op = "range"
            else:
                op = "max"
            gold = operation(op, values)
            if gold is None:
                continue
            cap = infer_domain(header, row["question"], values)
            per_policy = {p: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for p in policies}
            actual_changes = 0
            for i in range(len(values)):
                others = values[:i] + values[i + 1:]
                if not others:
                    continue
                without = operation(op, others)
                changed = not same(gold, without)
                actual_changes += changed
                for policy in policies:
                    lo, hi = bound_for(policy, others, values, cap)
                    v = influential(op, others, lo, hi)
                    cell = per_policy[policy]
                    if v and changed:
                        cell["tp"] += 1
                    elif v and not changed:
                        cell["fp"] += 1
                    elif not v and changed:
                        cell["fn"] += 1
                    else:
                        cell["tn"] += 1
            records.append({
                "qid": row["qid"], "doc": doc, "family": family, "op": op,
                "header": header, "n_values": len(values), "n_changes": actual_changes,
                "domain_cap": cap, "policies": per_policy,
            })

    def aggregate(subset):
        result = {}
        for policy in policies:
            tp = sum(r["policies"][policy]["tp"] for r in subset)
            fp = sum(r["policies"][policy]["fp"] for r in subset)
            fn = sum(r["policies"][policy]["fn"] for r in subset)
            tn = sum(r["policies"][policy]["tn"] for r in subset)
            n = tp + fp + fn + tn
            result[policy] = {
                "n": n,
                "acquisition_rate": round((tp + fp) / n, 4) if n else None,
                "precision": round(tp / (tp + fp), 4) if tp + fp else None,
                "recall": round(tp / (tp + fn), 4) if tp + fn else None,
                "false_negative_rate": round(fn / (tp + fn), 4) if tp + fn else None,
                "savings_vs_all": round(1 - (tp + fp) / n, 4) if n else None,
                "actual_change_rate": round((tp + fn) / n, 4) if n else None,
            }
        return result

    summary = {}
    for family in ("order", "sum"):
        subset = [r for r in records if r["family"] == family]
        docs = sorted({r["doc"] for r in subset})
        summary[family] = {"questions": len(subset), "documents": len(docs)}
        summary[family].update(aggregate(subset))
    by_op = {}
    for op in sorted({r["op"] for r in records}):
        subset = [r for r in records if r["op"] == op]
        by_op[op] = {"questions": len(subset), "cells": sum(
            r["policies"]["none"]["tp"] + r["policies"]["none"]["fp"]
            + r["policies"]["none"]["fn"] + r["policies"]["none"]["tn"] for r in subset)}
        by_op[op].update(aggregate(subset))
    summary["by_operation"] = by_op
    (OUT / "e35_decision_value.json").write_text(
        json.dumps({"summary": summary, "records": records}, indent=1) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()