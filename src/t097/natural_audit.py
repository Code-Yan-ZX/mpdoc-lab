"""Audit the natural-question coverage of the role-level cross-page interface."""

import argparse
from collections import Counter
import json
from pathlib import Path

from src.t091 import common

SOURCE = Path("research/results/T097/pubtables_qa_v3_test.jsonl")
OUT = Path("research/results/T097")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    rows = common.read_rows(SOURCE)
    categories = Counter(row["category"] for row in rows)
    cases = Counter(row.get("case_name") for row in rows)
    docs = {row["doc_id"] for row in rows}
    cross = [row for row in rows if row["category"] == "Cross-page Continuation"]
    carry = [row for row in rows if row.get("case_name") == "cross_page_header_carryover"]
    summary = {
        "source": str(SOURCE),
        "questions": len(rows),
        "documents": len(docs),
        "categories": dict(categories.most_common()),
        "cross_page_continuation": len(cross),
        "cross_page_continuation_documents": len({row["doc_id"] for row in cross}),
        "header_carryover_cases": len(carry),
        "header_carryover_documents": len({row["doc_id"] for row in carry}),
        "header_carryover_ids": [row["qid"] for row in carry],
        "role_level_two_value_interface": {
            "count": 2,
            "source": "T090 manual audit of the 26 header-carryover items",
            "documents": ["PMC10768938"],
            "note": "Two human-written items annotate the same continuation row's two values and the previous-page header boxes; the other 24 are table-level aggregation/counting or lack role-level boxes.",
        },
        "interpretation": "The four-box role-level interface is rare in the natural benchmark: 2 of 26 header-carryover items, and 2 of 2,086 questions overall. The benchmark fills a measurement gap rather than covering most natural table questions.",
    }
    common.write_json(args.out / "natural_audit.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1)[:3000])


if __name__ == "__main__":
    main()