"""T105 E38 analysis: evidence-space scaling, document-clustered statistics.

Reads e38_context_scaling.json, restricts to questions present at every K, and reports
accuracy with a document-clustered bootstrap, paired changes against K=0, and the
accuracy/cost frontier. McNemar's exact test is used for paired correctness.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

OUT = Path("research/results/T105")


def correct(row):
    try:
        return row.get("value") is not None and abs(
            float(row["value"]) - float(str(row["gold"]).replace(",", ""))
        ) <= max(1e-6, 1e-4 * abs(float(row["gold"])))
    except Exception:
        return False


def cluster_ci(rows, draws=4000, seed=0):
    """Document-clustered bootstrap of accuracy."""
    by_doc = defaultdict(list)
    for row in rows:
        by_doc[row["doc"]].append(int(correct(row)))
    docs = sorted(by_doc)
    if not docs:
        return None
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(draws):
        pick = rng.integers(0, len(docs), len(docs))
        total = sum(len(by_doc[docs[i]]) for i in pick)
        hits = sum(sum(by_doc[docs[i]]) for i in pick)
        values.append(hits / max(1, total))
    return [round(float(np.quantile(values, .025)), 4),
            round(float(np.quantile(values, .975)), 4)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="e38_context_scaling.json")
    parser.add_argument("--out", type=str, default="e38_analysis.json")
    args = parser.parse_args()
    rows = json.load(open(OUT / args.input))
    ks = sorted({r["k"] for r in rows})
    qids = defaultdict(set)
    for row in rows:
        qids[row["qid"]].add(row["k"])
    keep = {qid for qid, seen in qids.items() if seen.issuperset(ks)}
    rows = [r for r in rows if r["qid"] in keep]
    by_k = defaultdict(list)
    for row in rows:
        by_k[row["k"]].append(row)
    result = {"ks": ks, "questions": len(keep), "by_k": {}}
    for k in ks:
        subset = by_k[k]
        acc = sum(correct(r) for r in subset) / len(subset)
        result["by_k"][str(k)] = {
            "n": len(subset),
            "correct": sum(correct(r) for r in subset),
            "accuracy": round(acc, 4),
            "ci95_clustered": cluster_ci(subset),
            "extracted": sum(1 for r in subset if r.get("first") is not None
                             and r.get("second") is not None),
            "mean_images": round(np.mean([r["n_images"] for r in subset]), 2),
            "mean_pixels": int(np.mean([r["pixels"] for r in subset])),
        }
    # Paired comparisons against K=0.
    index = {(r["qid"], r["k"]): r for r in rows}
    base_k = ks[0]
    for k in ks[1:]:
        wins = losses = 0
        for qid in keep:
            a = correct(index[(qid, base_k)])
            b = correct(index[(qid, k)])
            if b and not a:
                wins += 1
            elif a and not b:
                losses += 1
        n_disc = wins + losses
        p = binomtest(wins, n_disc, 0.5).pvalue if n_disc else 1.0
        result["by_k"][str(k)]["vs_k0"] = {
            "wins": wins, "losses": losses, "ties": len(keep) - n_disc,
            "mcnemar_exact_p": round(float(p), 5),
        }
    # Accuracy by operation.
    by_op = defaultdict(lambda: defaultdict(list))
    for row in rows:
        op = "ratio" if "ratio" in row["qid"] else "diff"
        by_op[op][row["k"]].append(row)
    result["by_operation"] = {
        op: {str(k): round(sum(correct(r) for r in subset) / len(subset), 4)
             for k, subset in sorted(by_k.items()) if subset}
        for op, by_k in by_op.items()
    }
    (OUT / args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()