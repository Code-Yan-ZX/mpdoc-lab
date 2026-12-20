"""T105 E14: is answer-set stability across retrieval budgets a sufficiency signal?

For the 40-question MMLongBench dev panel, the same reader answers with k=1,2,3,6 pages.
If all four answers agree, is the answer more likely correct? This is the general-QA
analogue of the influence certificate: an invariant answer set over acquisition budgets.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path("research/results/T104")
OUT = Path("research/results/T105")
FILES = {"k1": "answer_top1_gpt6luna.jsonl", "k2": "answer_top2_gpt6luna.jsonl",
         "k3": "answer_k3_gpt6luna.jsonl", "k6": "answer_k6_gpt6luna.jsonl"}


def norm(answer):
    text = str(answer).strip().lower()
    text = re.sub(r"[\s,]+", " ", text)
    try:
        return str(round(float(text.replace("%", "")), 4))
    except Exception:
        return text


def main():
    data = {}
    for key, filename in FILES.items():
        path = ROOT / filename
        if not path.exists():
            continue
        for line in open(path):
            row = json.loads(line)
            data.setdefault((row["doc_id"], row["question"]), {})[key] = row
    rows = []
    for key, by_k in data.items():
        if len(by_k) < len(FILES):
            continue
        answers = [norm(by_k[k]["predicted_answer"]) for k in FILES]
        stable = len(set(answers)) == 1
        scores = {k: by_k[k]["score"] for k in FILES}
        majority = Counter(answers).most_common(1)[0][0]
        rows.append({"key": list(key), "stable": int(stable), "answers": answers,
                     "scores": scores, "majority": majority,
                     "majority_matches_k2": int(majority == norm(by_k["k2"]["predicted_answer"]))})
    summary = {"n": len(rows), "stable": sum(r["stable"] for r in rows),
               "majority_matches_k2": sum(r["majority_matches_k2"] for r in rows),
               "by_stability": {}}
    for stable in (1, 0):
        sub = [r for r in rows if r["stable"] == stable]
        if not sub:
            continue
        summary["by_stability"][str(stable)] = {
            "n": len(sub),
            "accuracy": {k: round(sum(r["scores"][k] for r in sub) / len(sub), 4)
                         for k in FILES},
        }
    (OUT / "e14_answer_stability.json").write_text(json.dumps(
        {"summary": summary, "rows": rows}, indent=1) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()