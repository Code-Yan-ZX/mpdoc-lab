"""T105 E38 hard-distractor analysis: table/evidence pages versus random pages.

Compares the hard arm (distractors drawn from the document's table/evidence pages) with
the random arm on the same questions and K. Reports accuracy, paired wins/losses, and a
document-clustered bootstrap of the difference.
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


def cluster_ci(by_doc, draws=4000, seed=0):
    docs = sorted(by_doc)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(draws):
        pick = rng.integers(0, len(docs), len(docs))
        vals = np.concatenate([by_doc[docs[i]] for i in pick])
        out.append(float(vals.mean()))
    return [round(float(np.quantile(out, .025)), 4), round(float(np.quantile(out, .975)), 4)]


def main():
    hard = json.load(open(OUT / "e38_hard.json"))
    random_rows = []
    for name in ("e38_context_scaling.json", "e38_context_hi.json"):
        random_rows.extend(json.load(open(OUT / name)))
    random = {(r["qid"], r["k"]): r for r in random_rows}
    hard_map = {(r["qid"], r["k"]): r for r in hard}
    result = {"by_k": {}}
    for k in sorted({r["k"] for r in hard}):
        qids = [q for (q, kk) in hard_map if kk == k and (q, k) in random]
        if not qids:
            continue
        h = [hard_map[(q, k)] for q in qids]
        r = [random[(q, k)] for q in qids]
        diffs = [int(correct(a)) - int(correct(b)) for a, b in zip(h, r)]
        by_doc = defaultdict(list)
        for q, d in zip(qids, diffs):
            by_doc[hard_map[(q, k)]["doc"]].append(d)
        result["by_k"][str(k)] = {
            "n": len(qids),
            "hard_correct": sum(correct(x) for x in h),
            "hard_accuracy": round(sum(correct(x) for x in h) / len(h), 4),
            "random_correct": sum(correct(x) for x in r),
            "random_accuracy": round(sum(correct(x) for x in r) / len(r), 4),
            "paired_delta": round(float(np.mean(diffs)), 4),
            "ci95_clustered": cluster_ci(by_doc),
            "hard_wins": sum(d > 0 for d in diffs),
            "hard_losses": sum(d < 0 for d in diffs),
        }
    (OUT / "e38_hard_analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()