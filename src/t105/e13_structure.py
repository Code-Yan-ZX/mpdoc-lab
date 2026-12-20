"""T105 E13: do algebraic constraints rescue missing aggregates on general tables?

Financial statements expose identities (totals, subtotals) that can close a sum without
reading every cell. General scientific tables may not. We measure the prevalence of three
constraints in the 6,352 numeric column instances:

  * total identity: a row labeled total/sum equals the sum of the other rows;
  * percentage whole: a %-headed column sums to 100 (or 1);
  * monotonic order: values are monotone in row order (a prior for the endpoint extreme).

Then we delete half the non-constraint cells and ask whether the constraint recovers the
aggregate: the total row gives the sum; the endpoint gives the max; the percentage whole
gives a single missing cell. This bounds how much structure can substitute for closure.
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, ".")
from src.t105.common import iter_instances, stable_seed  # noqa: E402

OUT = Path("research/results/T105")
TOTAL = re.compile(r"\b(total|totals|sum|overall|combined|aggregate)\b", re.I)
PCT = re.compile(r"(%|percent|percentage|rate|ratio|proportion|fraction|share)", re.I)
MASKS = 5


def main():
    stats = {"instances": 0, "total_label": 0, "total_identity": 0,
             "pct_header": 0, "pct_whole": 0, "monotonic": 0}
    sum_total = {"n": 0, "exact": 0}
    max_mono = {"n": 0, "exact": 0}
    pct_recover = {"n": 0, "exact": 0}
    rng = random.Random(0)
    for inst in iter_instances(min_values=6):
        stats["instances"] += 1
        vals = inst.values
        rows = inst.rows
        seq = [vals[r] for r in rows]
        total_rows = [r for r in rows if TOTAL.search(inst.labels.get(r, "") or "")]
        identity_rows = []
        for tr in total_rows:
            others = [vals[r] for r in rows if r != tr]
            if others and abs(vals[tr] - sum(others)) <= 1e-6 * max(1.0, abs(sum(others))):
                identity_rows.append(tr)
        if total_rows:
            stats["total_label"] += 1
        if identity_rows:
            stats["total_identity"] += 1
            tr = identity_rows[0]
            # Delete half of the non-total cells; recover from the total row if observed.
            for _ in range(MASKS):
                kept = {r: v for r, v in vals.items() if r == tr or rng.random() >= 0.5}
                if tr not in kept:
                    continue
                sum_total["n"] += 1
                true_sum = sum(v for r, v in vals.items() if r != tr)
                if abs(kept[tr] - true_sum) <= 1e-6 * max(1.0, abs(true_sum)):
                    sum_total["exact"] += 1
        if PCT.search(inst.header or ""):
            stats["pct_header"] += 1
            s = sum(seq)
            if abs(s - 100.0) <= 1e-6 * 100 or abs(s - 1.0) <= 1e-6:
                stats["pct_whole"] += 1
                # Delete one cell; recover it from the whole.
                idx = rng.randrange(len(seq))
                observed = sum(seq) - seq[idx]
                pct_recover["n"] += 1
                if abs((100.0 if abs(s - 100.0) < 1e-6 else 1.0) - observed - seq[idx]) <= 1e-6:
                    pct_recover["exact"] += 1
        if len(seq) >= 4:
            inc = all(seq[i] <= seq[i + 1] for i in range(len(seq) - 1))
            dec = all(seq[i] >= seq[i + 1] for i in range(len(seq) - 1))
            # All-equal columns counted once.
            if inc or dec:
                stats["monotonic"] += 1
                endpoint = len(rows) - 1 if inc else 0
                for _ in range(MASKS):
                    kept = {r: v for r, v in vals.items()
                            if r == rows[endpoint] or rng.random() >= 0.5}
                    if rows[endpoint] not in kept:
                        continue
                    max_mono["n"] += 1
                    if abs(kept[rows[endpoint]] - max(vals.values())) <= 1e-9:
                        max_mono["exact"] += 1
    summary = dict(stats)
    summary["total_identity_rate"] = round(stats["total_identity"] / stats["instances"], 4)
    summary["pct_whole_rate"] = round(stats["pct_whole"] / stats["instances"], 4)
    summary["monotonic_rate"] = round(stats["monotonic"] / stats["instances"], 4)
    summary["sum_from_total"] = {
        "n": sum_total["n"],
        "exact": sum_total["exact"],
        "exact_rate": round(sum_total["exact"] / sum_total["n"], 4) if sum_total["n"] else None,
    }
    summary["max_from_endpoint"] = {
        "n": max_mono["n"],
        "exact": max_mono["exact"],
        "exact_rate": round(max_mono["exact"] / max_mono["n"], 4) if max_mono["n"] else None,
    }
    (OUT / "e13_structure.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()