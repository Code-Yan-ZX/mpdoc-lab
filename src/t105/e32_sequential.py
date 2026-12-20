"""T105 E32: sequential, cost-aware view acquisition on natural row-cell questions.

Policies acquire views in a chosen order and stop as soon as a majority agrees:
  seq_a  start with the two 3B views; add 8B-900 on disagreement; add 8B-700 if still split
  seq_b  start with 8B-900 + 3B crop; add 3B full; add 8B-700
  fixed_3of4 / fixed_2of4  acquire all four views, then require 3/4 or 2/4 agreement
  raw_3b  two 3B views only (stop on agreement, else abstain)

Metrics: coverage, precision, correct, mean views acquired.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

ROOT = Path("research/results/T105")
OUT = ROOT / "e32_sequential.json"
FILES = {
    "3b_full": "e21_vlm_fullpage.json",
    "3b_crop": "e21_vlm_crop.json",
    "8b_700": "e21_vlm_crop_8b.json",
    "8b_900": "e21_vlm_crop_8b900.json",
}


def correct(value, gold):
    try:
        return int(abs(float(value) - float(str(gold).replace(",", "")))
                   <= max(1e-6, 1e-4 * abs(float(gold))))
    except Exception:
        return 0


def majority(values):
    known = [v for v in values if v is not None]
    counts = collections.Counter(round(v, 6) for v in known)
    if not counts:
        return None, 0
    top = counts.most_common()
    best_count = top[0][1]
    leaders = [value for value, count in top if count == best_count]
    if len(leaders) != 1:
        return None, best_count
    return leaders[0], best_count


def run_policy(rows, order, need_final=2):
    correct_count = 0
    views_total = 0
    answered = 0
    for row in rows:
        acquired = 0
        answer = None
        for i, name in enumerate(order):
            acquired += 1
            values = [row["values"][n] for n in order[: i + 1]]
            consensus, agree = majority(values)
            if consensus is not None and agree >= need_final:
                answer = consensus
                break
        views_total += acquired
        if answer is not None:
            answered += 1
            correct_count += correct(answer, row["gold"])
    n = len(rows)
    return {"coverage": round(answered / n, 4), "correct": correct_count,
            "precision": round(correct_count / answered, 4) if answered else None,
            "mean_views": round(views_total / n, 3)}


def fixed(rows, need):
    answered = correct_count = 0
    for row in rows:
        consensus, agree = majority(list(row["values"].values()))
        if agree >= need:
            answered += 1
            correct_count += correct(consensus, row["gold"])
    return {"coverage": round(answered / len(rows), 4), "correct": correct_count,
            "precision": round(correct_count / answered, 4) if answered else None,
            "mean_views": 4.0}


def main():
    views = {name: {r["qid"]: r for r in json.load(open(ROOT / path))}
             for name, path in FILES.items()}
    rows = []
    for qid in views["3b_full"]:
        rows.append({"qid": qid, "gold": views["3b_full"][qid]["gold"],
                     "values": {name: views[name][qid].get("value") for name in views}})
    result = {
        "n": len(rows),
        "raw_3b": run_policy(rows, ["3b_full", "3b_crop"], need_final=2),
        "seq_a": run_policy(rows, ["3b_full", "3b_crop", "8b_900", "8b_700"],
                            need_final=2),
        "seq_b": run_policy(rows, ["8b_900", "3b_crop", "3b_full", "8b_700"],
                            need_final=2),
        "fixed_2of4": fixed(rows, 2),
        "fixed_3of4": fixed(rows, 3),
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()