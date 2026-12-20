"""T105 E10b: natural acquisition capacity on financial statements.

For each operand used by the 21 T104 financial cases, search every other page for the same
exact line-item label and the same fiscal-year column. The operand is recoverable if an
alternative page yields the same value; it is uniquely recoverable if exactly one does.
This measures how much targeted acquisition can recover when an operand is missing, and
therefore when the correct action is abstention.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
import src.t104.fin_statements as fs  # noqa: E402
from src.t104.fin_template import infer_year  # noqa: E402

ROOT = Path("research/results/T104")
OUT = Path("research/results/T105")


def main():
    cases = json.load(open(ROOT / "fin_template.json"))
    rows = []
    for case in cases:
        if case.get("status") != "ok" or not case.get("detail"):
            continue
        year = infer_year(case["question"])
        for role, info in case["detail"].items():
            off = -1 if role.endswith("_prior") else 0
            label, original, page0 = info["label"], info["value"], info["page"]
            alternatives = []
            for page in sorted(fs.TEXT[case["doc_id"]]):
                if page == page0:
                    continue
                nums, _ = fs.block_numbers(case["doc_id"], page, label)
                if not nums:
                    continue
                idx = fs.year_order(case["doc_id"], page, year + off)
                if len(nums) > idx:
                    alternatives.append({"page": page, "value": nums[idx]})
            correct = [a for a in alternatives
                       if abs(a["value"] - original) <= max(1e-9, 1e-6 * abs(original))]
            rows.append({
                "doc": case["doc_id"], "role": role, "label": label,
                "original_value": original, "original_page": page0,
                "n_alternatives": len(alternatives),
                "n_correct": len(correct),
                "unique_correct": len(correct) == 1,
                "recoverable": bool(correct),
                "alternatives": alternatives[:8],
            })
    summary = {
        "operands": len(rows),
        "with_alternative": sum(1 for r in rows if r["n_alternatives"] > 0),
        "recoverable": sum(1 for r in rows if r["recoverable"]),
        "uniquely_recoverable": sum(1 for r in rows if r["unique_correct"]),
        "by_role": {},
    }
    for role in sorted({r["role"] for r in rows}):
        sub = [r for r in rows if r["role"] == role]
        summary["by_role"][role] = {
            "n": len(sub),
            "recoverable": sum(1 for r in sub if r["recoverable"]),
            "unique": sum(1 for r in sub if r["unique_correct"]),
        }
    (OUT / "e10_fin_redundancy.json").write_text(json.dumps(rows, indent=1))
    (OUT / "e10_fin_redundancy_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()