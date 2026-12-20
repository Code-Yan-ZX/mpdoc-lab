"""T105 E16: boundary conditions of the sensitivity law.

Proposition 1 assumes the answer changes whenever at least one critical artifact is
deleted. This experiment constructs columns where that premise fails and computes the
*exact* change probability by enumerating deletion subsets:

  distinct      all values distinct, positive
  zero          some values are zero (sum is unchanged by deleting a zero)
  duplicate_max several copies of the maximum (max changes only when all are deleted)
  cancel        positive/negative pairs that cancel (deleting both leaves the sum unchanged)

For each column and operation we compare the exact probability with `1-(1-r)^k`, where k is
the single-deletion influence cardinality. This bounds when the law is exact and when it is
a first-order approximation.
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

OUT = Path("research/results/T105")
RATES = (0.05, 0.1, 0.2, 0.35, 0.5)


def exact_change(values, op, rate):
    n = len(values)
    full = (sum(values) if op == "sum" else max(values))
    changed = 0.0
    total = 0.0
    for mask in range(1 << n):
        prob = 1.0
        kept = []
        for i, v in enumerate(values):
            if mask & (1 << i):
                prob *= rate
            else:
                prob *= (1 - rate)
                kept.append(v)
        total += prob
        if not kept:
            changed += prob
            continue
        answer = sum(kept) if op == "sum" else max(kept)
        if abs(answer - full) > 1e-12:
            changed += prob
    return changed / total if total else None


def k_of(values, op):
    full = (sum(values) if op == "sum" else max(values))
    k = 0
    for i in range(len(values)):
        kept = values[:i] + values[i + 1:]
        answer = sum(kept) if op == "sum" else max(kept)
        if abs(answer - full) > 1e-12:
            k += 1
    return k


def main():
    columns = {
        "distinct": list(range(1, 13)),
        "zero": [0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        "duplicate_max": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10],
        "cancel": [5, -5, 4, -4, 3, -3, 2, -2, 1, -1, 6, 7],
    }
    result = {}
    for name, values in columns.items():
        result[name] = {}
        for op in ("sum", "max"):
            k = k_of(values, op)
            entry = {"k": k, "values": values, "rates": {}}
            for rate in RATES:
                exact = exact_change(values, op, rate)
                predicted = 1 - (1 - rate) ** k
                entry["rates"][str(rate)] = {
                    "exact": round(exact, 6),
                    "predicted": round(predicted, 6),
                    "diff": round(exact - predicted, 6),
                }
            result[name][op] = entry
    (OUT / "e16_law_falsification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()