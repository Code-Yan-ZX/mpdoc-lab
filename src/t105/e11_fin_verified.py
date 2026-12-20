"""T105 E11: verified re-acquisition of missing financial operands.

E10b found that 22/50 financial operands used by the T104 cases have a value-matching
second occurrence elsewhere in the document, and 12 have a unique one. A naive acquisition
policy that takes the first matching label can pick a wrong value (different year/statement).
Here we compare:

  * no acquisition: abstain whenever the operand is missing;
  * first match: take the first alternative label occurrence;
  * verified: accept an alternative only if the label matches exactly and all observed
    occurrences agree on one value; otherwise abstain.

The original operand's page is treated as missing; all other pages are searched. This is a
natural, parser-free test of the certificate that AIRA uses before accepting acquired
evidence.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
import src.t104.fin_statements as fs  # noqa: E402
from src.t104.fin_template import TITLES, infer_year  # noqa: E402

ROOT = Path("research/results/T104")
OUT = Path("research/results/T105")
STMT = {"inv": "balance", "ar": "balance", "ap": "balance", "cash": "balance",
        "sti": "balance", "ca": "balance", "cl": "balance", "assets": "balance",
        "equity": "balance", "ppe": "balance", "ltd": "balance", "cur_ltd": "balance",
        "cfo": "cashflow", "da": "cashflow", "capex": "cashflow"}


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
            base = role[:-6] if role.endswith("_prior") else role
            stmt = STMT.get(base, "income")
            titles = [t.lower() for t in TITLES.get(stmt, [])]
            alternatives = []
            for page in sorted(fs.TEXT[case["doc_id"]]):
                if page == page0:
                    continue
                text_low = fs.TEXT[case["doc_id"]][page].lower()
                if titles and not any(t in text_low for t in titles):
                    continue
                nums, _ = fs.block_numbers(case["doc_id"], page, label)
                if not nums:
                    continue
                idx = fs.year_order(case["doc_id"], page, year + off)
                if len(nums) > idx:
                    alternatives.append({"page": page, "value": nums[idx]})
            values = sorted({round(a["value"], 9) for a in alternatives})
            verified = values[0] if len(values) == 1 else None
            first = alternatives[0]["value"] if alternatives else None
            tol = max(1e-9, 1e-6 * abs(original))

            def ok(value):
                return value is not None and abs(value - original) <= tol

            rows.append({
                "doc": case["doc_id"], "role": role, "label": label,
                "original_value": original,
                "n_alternatives": len(alternatives),
                "n_distinct_values": len(values),
                "verified_value": verified,
                "verified_recovered": int(ok(verified)),
                "verified_wrong": int(verified is not None and not ok(verified)),
                "first_value": first,
                "first_recovered": int(ok(first)),
                "first_wrong": int(first is not None and not ok(first)),
                "abstained": int(verified is None),
            })
    summary = {
        "operands": len(rows),
        "with_alternative": sum(1 for r in rows if r["n_alternatives"] > 0),
        "verified_recovered": sum(r["verified_recovered"] for r in rows),
        "verified_wrong": sum(r["verified_wrong"] for r in rows),
        "first_recovered": sum(r["first_recovered"] for r in rows),
        "first_wrong": sum(r["first_wrong"] for r in rows),
        "abstained": sum(r["abstained"] for r in rows),
        "by_role": {},
    }
    for role in sorted({r["role"] for r in rows}):
        sub = [r for r in rows if r["role"] == role]
        summary["by_role"][role] = {
            "n": len(sub),
            "verified_recovered": sum(r["verified_recovered"] for r in sub),
            "first_recovered": sum(r["first_recovered"] for r in sub),
        }
    (OUT / "e11_fin_verified.json").write_text(json.dumps(rows, indent=1))
    (OUT / "e11_fin_verified_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()