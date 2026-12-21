"""T105 E45: reads-to-answer curves for predictive decision value on natural order stats.

E36 showed that cross-column features rank the argmax (AUC .688) and that the first pivotal
row appears after 33.5% of rows versus 50% random. This experiment turns that into an
acquisition result: acquire rows in ranked order, answer with the observed maximum (or
top-2 difference), and measure accuracy versus the fraction of rows read.

Baselines: random order, row position, and reverse position. Leave-one-document-out model,
same as E36; no target value is a feature.

Outputs: research/results/T105/e45_order_acquisition.json
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.t105.e36_dependency_value import (  # noqa: E402
    FEATURE_SETS, build_questions, fit_logistic, predict,
)

OUT = Path("research/results/T105")
BUDGETS = (0.25, 0.5, 0.75, 1.0)


def order_rows(rows, method, rng):
    if method == "model":
        p = [row["p"] for row in rows]
        return sorted(range(len(rows)), key=lambda i: -p[i])
    if method == "random":
        idx = list(range(len(rows)))
        rng.shuffle(idx)
        return idx
    if method == "position":
        return sorted(range(len(rows)), key=lambda i: rows[i]["row"])
    if method == "reverse":
        return sorted(range(len(rows)), key=lambda i: -rows[i]["row"])
    raise ValueError(method)


def simulate(questions, predictions, target, method, seed=0):
    rng = random.Random(seed)
    by_qid = defaultdict(list)
    for q in questions:
        by_qid[q["qid"]].append(q)
    reads, acc = [], {b: [] for b in BUDGETS}
    for qid, rows in by_qid.items():
        for row in rows:
            row["p"] = predictions[qid].get(row["row"], 0.0)
        order = order_rows(rows, method, rng)
        n = len(rows)
        values = np.array([rows[i]["value"] for i in order], dtype=float)
        # For max: correct once the acquired set contains the true maximum.
        if target == "is_max":
            full = max(values)
            hit = None
            for k in range(1, n + 1):
                if values[:k].max() == full:
                    hit = k
                    break
            reads.append((hit or n) / n)
            for b in BUDGETS:
                k = max(1, int(np.ceil(b * n)))
                acc[b].append(1.0 if values[:k].max() == full else 0.0)
        else:  # in_top2
            full = set(np.argsort(-values)[:2].tolist())
            hit = None
            for k in range(1, n + 1):
                if full.issubset(set(range(k))):
                    hit = k
                    break
            reads.append((hit or n) / n)
            for b in BUDGETS:
                k = max(2, int(np.ceil(b * n)))
                acc[b].append(1.0 if full.issubset(set(range(k))) else 0.0)
    return {
        "questions": len({q["qid"] for q in questions}),
        "rows": len(questions),
        "mean_read_fraction": round(float(np.mean(reads)), 4),
        "accuracy_at_budget": {str(b): round(float(np.mean(acc[b])), 4) for b in BUDGETS},
    }


def main():
    questions = build_questions()
    docs = sorted({q["doc"] for q in questions})
    results = {}
    for target in ("is_max", "in_top2"):
        predictions = defaultdict(dict)
        for doc in docs:
            train = [q for q in questions if q["doc"] != doc]
            test = [q for q in questions if q["doc"] == doc]
            if not train or not test:
                continue
            Xtr = np.array([q["features"] for q in train], dtype=float)
            ytr = np.array([q[target] for q in train], dtype=float)
            if ytr.sum() == 0 or ytr.sum() == len(ytr):
                continue
            model = fit_logistic(Xtr, ytr)
            Xte = np.array([q["features"] for q in test], dtype=float)
            p = predict(model, Xte)
            for q, prob in zip(test, p):
                predictions[q["qid"]][q["row"]] = float(prob)
        test_questions = [q for q in questions if q["qid"] in predictions]
        results[target] = {}
        for method in ("model", "position", "reverse", "random"):
            results[target][method] = simulate(test_questions, predictions, target, method)
    (OUT / "e45_order_acquisition.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()