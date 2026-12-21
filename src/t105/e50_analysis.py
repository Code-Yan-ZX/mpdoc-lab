"""T105 E50 analysis: head-to-head with the local DocLens run.

Joins the E50 top-2 answers with gpt-6-luna scores and the T049 DocLens per-question scores.
Reports full-coverage accuracy (DocLens vs our 8B ColPali-top-2 reader), paired wins/losses,
and the agreement-gated coverage/precision.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

OUT = Path("research/results/T105")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=str, default="e50_doclens_compare.json")
    parser.add_argument("--judge", type=str, default="e50_doclens_judge.jsonl")
    parser.add_argument("--out", type=str, default="e50_doclens_analysis.json")
    args = parser.parse_args()
    data = json.load(open(OUT / args.results))["rows"]
    judged = {}
    for line in open(OUT / args.judge):
        row = json.loads(line)
        judged[(row["doc_id"], row["question"])] = bool(row.get("score"))
    rows = []
    for row in data:
        key = (row.get("doc_id"), row.get("question"))
        if key in judged:
            rows.append({**row, "ours_correct": judged[key]})
    n = len(rows)
    doclens = sum(1 for r in rows if r.get("doclens_score"))
    ours = sum(1 for r in rows if r.get("ours_correct"))
    wins = sum(1 for r in rows if r["ours_correct"] and not r.get("doclens_score"))
    losses = sum(1 for r in rows if r.get("doclens_score") and not r["ours_correct"])
    agree = [r for r in rows if r.get("agree")]
    summary = {
        "n": n,
        "doclens_correct": doclens,
        "doclens_accuracy": round(doclens / n, 4) if n else None,
        "ours_correct": ours,
        "ours_accuracy": round(ours / n, 4) if n else None,
        "wins": wins,
        "losses": losses,
        "agreement_coverage": round(len(agree) / n, 4) if n else None,
        "agreement_correct": sum(1 for r in agree if r["ours_correct"]),
        "agreement_precision": round(
            sum(1 for r in agree if r["ours_correct"]) / len(agree), 4) if agree else None,
        "by_group": {},
    }
    for group in sorted({r.get("group") for r in rows if r.get("group")}):
        subset = [r for r in rows if r.get("group") == group]
        summary["by_group"][group] = {
            "n": len(subset),
            "doclens_correct": sum(1 for r in subset if r.get("doclens_score")),
            "ours_correct": sum(1 for r in subset if r["ours_correct"]),
            "agreement": sum(1 for r in subset if r.get("agree")),
        }
    # Document-clustered bootstrap of ours - doclens.
    by_doc = defaultdict(list)
    for r in rows:
        by_doc[r["doc_id"]].append(int(r["ours_correct"]) - int(bool(r.get("doclens_score"))))
    import numpy as np
    docs = sorted(by_doc)
    rng = np.random.default_rng(0)
    vals = []
    for _ in range(4000):
        pick = rng.integers(0, len(docs), len(docs))
        vals.append(float(np.concatenate([by_doc[docs[i]] for i in pick]).mean()))
    summary["paired_delta"] = round(float(np.mean([np.mean(v) for v in by_doc.values()])), 4)
    summary["paired_delta_ci95"] = [round(float(np.quantile(vals, .025)), 4),
                                    round(float(np.quantile(vals, .975)), 4)]
    summary["documents"] = len(docs)
    (OUT / args.out).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()