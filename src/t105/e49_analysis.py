"""T105 E49 analysis: judged base correctness + gold/non-gold page influence.

Joins the E49 condition rows with gpt-6-luna base scores, then asks:
  - on base-correct questions, how often does removing a gold page change the answer?
  - how often does adding a non-gold page change a base-correct answer?
  - is the difference significant (Fisher exact on changed/not)?
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from scipy.stats import fisher_exact

OUT = Path("research/results/T105")


def main():
    data = json.load(open(OUT / "e49_lookup_large.json"))
    rows = data["rows"]
    judged = {}
    for line in open(OUT / "e49_lookup_large_judge.jsonl"):
        row = json.loads(line)
        judged[(row["doc_id"], row["question"])] = bool(row.get("score"))
    out = []
    for row in rows:
        key = (row["doc"], row["question"])
        row["base_correct"] = judged.get(key)
        out.append(row)
    base_ok = [r for r in out if r["base_correct"]]
    drop_ops = sum(len(r["gold_pages"]) for r in base_ok if len(r["gold_pages"]) > 1)
    drop_chg = sum(len(r["drop_changes"]) for r in base_ok)
    add_ops = sum(1 for r in base_ok if "add_distractor" in r["conditions"])
    add_chg = sum(1 for r in base_ok if r["add_changes"])
    # Fisher: drop changed vs not; add changed vs not (base-correct only).
    table = [[drop_chg, drop_ops - drop_chg], [add_chg, add_ops - add_chg]]
    odds, p = fisher_exact(table)
    result = {
        "n": len(out),
        "base_correct": len(base_ok),
        "base_accuracy": round(len(base_ok) / len(out), 4) if out else None,
        "base_ok_drop_opportunities": drop_ops,
        "base_ok_drop_changes": drop_chg,
        "base_ok_add_opportunities": add_ops,
        "base_ok_add_changes": add_chg,
        "fisher_table": table,
        "fisher_p": round(float(p), 4),
        "all_drop_opportunities": sum(len(r["gold_pages"]) for r in out
                                      if len(r["gold_pages"]) > 1),
        "all_drop_changes": sum(len(r["drop_changes"]) for r in out),
        "all_add_opportunities": sum(1 for r in out if "add_distractor" in r["conditions"]),
        "all_add_changes": sum(1 for r in out if r["add_changes"]),
    }
    (OUT / "e49_lookup_large_analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()