"""T106 paired statistics for the financial and table blind tests."""
from __future__ import annotations

import json
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path("research/results/T106")
SEED = 20261221


def mcnemar_exact(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def cluster_ci(diffs_by_doc, draws=4000, seed=SEED):
    docs = sorted(diffs_by_doc)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(draws):
        pick = rng.integers(0, len(docs), len(docs))
        vals.append(float(np.concatenate([diffs_by_doc[docs[i]] for i in pick]).mean()))
    return [round(float(np.quantile(vals, .025)), 4),
            round(float(np.quantile(vals, .975)), 4)]


def financial():
    rows = [json.loads(l) for l in open(ROOT / "fin_blind_rows.jsonl")]
    out = {}
    for arm in ("S0", "REL", "ADJ", "RND", "IDR", "IDR_SEL", "ORACLE"):
        diffs = defaultdict(list)
        wins = losses = 0
        for r in rows:
            a = int(r["arms"][arm]["correct"])
            b = int(r["arms"]["S0"]["correct"])
            diffs[r["doc"]].append(a - b)
            wins += a and not b
            losses += b and not a
        out[arm] = {
            "correct": sum(r["arms"][arm]["correct"] for r in rows),
            "wins": wins, "losses": losses,
            "mcnemar_exact_p": round(mcnemar_exact(wins, losses), 4),
            "cluster_ci95": cluster_ci(diffs),
            "companies_rescued": sorted({r["doc"] for r in rows
                                        if r["arms"][arm]["correct"]
                                        and not r["arms"]["S0"]["correct"]}),
        }
    return out


def tables():
    rows = [json.loads(l) for l in open(ROOT / "table_blind_rows.jsonl")]
    out = {}
    for arm in ("EXP", "REL", "ADJ", "RND", "IDR", "TRIG1"):
        diffs = [int(r["arms"][arm]["strict"]) - int(r["base"]) for r in rows]
        wins = sum(1 for d in diffs if d > 0)
        losses = sum(1 for d in diffs if d < 0)
        out[arm] = {
            "correct": sum(r["arms"][arm]["strict"] for r in rows),
            "wins": wins, "losses": losses,
            "mcnemar_exact_p": round(mcnemar_exact(wins, losses), 4),
            "cluster_ci95": cluster_ci({r["id"]: [int(r["arms"][arm]["strict"])
                                                 - int(r["base"])] for r in rows}),
            "rescued_ids": [r["id"] for r in rows
                            if r["arms"][arm]["strict"] and not r["base"]],
        }
    return out


def main():
    result = {"financial": financial(), "tables": tables()}
    (ROOT / "paired_stats.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()