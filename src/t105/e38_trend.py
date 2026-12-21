"""T105 E38 trend analysis: paired ordered-alternative test over the K dose.

Joins the low-dose (K=0,2,4,8) and high-dose (K=16,24) runs and asks whether accuracy
decreases monotonically with the number of distractor pages. Individual K-vs-0 McNemar
tests are underpowered; Page's L is the paired test for an ordered alternative.

Outputs: research/results/T105/e38_trend.json
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path("research/results/T105")


def correct(row):
    try:
        return row.get("value") is not None and abs(
            float(row["value"]) - float(str(row["gold"]).replace(",", ""))
        ) <= max(1e-6, 1e-4 * abs(float(row["gold"])))
    except Exception:
        return False


def cluster_ci(values_by_doc, draws=4000, seed=0):
    docs = sorted(values_by_doc)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(draws):
        pick = rng.integers(0, len(docs), len(docs))
        total = sum(len(values_by_doc[docs[i]]) for i in pick)
        hits = sum(sum(values_by_doc[docs[i]]) for i in pick)
        out.append(hits / max(1, total))
    return [round(float(np.quantile(out, .025)), 4), round(float(np.quantile(out, .975)), 4)]


def page_test(matrix, draws=10000, seed=0):
    """matrix: (n_questions, n_doses) correctness; permutation Page's L."""
    matrix = np.asarray(matrix, dtype=float)
    n, k = matrix.shape
    doses = np.arange(1, k + 1)

    def statistic(mat):
        ranks = np.zeros_like(mat)
        for i in range(len(mat)):
            order = np.argsort(mat[i], kind="mergesort")
            r = np.empty(k, dtype=float)
            r[order] = np.arange(1, k + 1)
            # average ties
            for value in np.unique(mat[i]):
                idx = mat[i] == value
                r[idx] = r[idx].mean()
            ranks[i] = r
        return float((ranks.sum(0) * doses).sum())

    observed = statistic(matrix)
    rng = np.random.default_rng(seed)
    lower = upper = 0
    for _ in range(draws):
        perm = np.array([rng.permutation(k) for _ in range(n)])
        shuffled = np.take_along_axis(matrix, perm, axis=1)
        value = statistic(shuffled)
        lower += value <= observed
        upper += value >= observed
    p_lower = (lower + 1) / (draws + 1)
    p_upper = (upper + 1) / (draws + 1)
    return {"L": observed,
            "p_decreasing": p_lower,
            "p_increasing": p_upper,
            "p_two_sided": min(1.0, 2 * min(p_lower, p_upper))}


def main():
    rows = []
    for name in ("e38_context_scaling.json", "e38_context_hi.json"):
        path = OUT / name
        if path.exists():
            rows.extend(json.load(open(path)))
    by_qid = defaultdict(dict)
    doc = {}
    for row in rows:
        by_qid[row["qid"]][row["k"]] = int(correct(row))
        doc[row["qid"]] = row["doc"]
    ks = sorted({k for d in by_qid.values() for k in d})
    qids = [q for q, d in by_qid.items() if all(k in d for k in ks)]
    result = {"ks": ks, "questions": len(qids), "by_k": {}}
    for k in ks:
        values = [by_qid[q][k] for q in qids]
        by_doc = defaultdict(list)
        for q, v in zip(qids, values):
            by_doc[doc[q]].append(v)
        result["by_k"][str(k)] = {
            "n": len(values),
            "correct": int(sum(values)),
            "accuracy": round(float(np.mean(values)), 4),
            "ci95_clustered": cluster_ci(by_doc),
        }
    matrix = [[by_qid[q][k] for k in ks] for q in qids]
    result["page_test"] = page_test(matrix)
    # Paired differences vs K=0 with document-clustered bootstrap.
    base = ks[0]
    for k in ks[1:]:
        diffs = np.array([by_qid[q][k] - by_qid[q][base] for q in qids], dtype=float)
        by_doc = defaultdict(list)
        for q, d in zip(qids, diffs):
            by_doc[doc[q]].append(d)
        docs = sorted(by_doc)
        rng = np.random.default_rng(1)
        boot = []
        for _ in range(4000):
            pick = rng.integers(0, len(docs), len(docs))
            vals = np.concatenate([by_doc[docs[i]] for i in pick])
            boot.append(float(vals.mean()))
        wins = int((diffs > 0).sum())
        losses = int((diffs < 0).sum())
        result["by_k"][str(k)]["vs_k0"] = {
            "accuracy_delta": round(float(diffs.mean()), 4),
            "ci95_clustered": [round(float(np.quantile(boot, .025)), 4),
                               round(float(np.quantile(boot, .975)), 4)],
            "wins": wins, "losses": losses,
        }
    (OUT / "e38_trend.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()