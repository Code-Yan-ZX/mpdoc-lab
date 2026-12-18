"""Inject reference header/value edges into the coverage failures and rebind."""

import argparse
from collections import Counter
import copy
import json
from pathlib import Path

from src.t087 import binding
from src.t088 import reader
from src.t090 import followup
from src.t091 import common

OUT = Path("research/results/T101")
FAILURES = Path("research/results/T091/failure_audit.jsonl")


def _part_box(reference, page):
    for part in reference["parts"]:
        if part["page"] == page:
            return part["bbox"]
    return None


def gold_header_views(doc):
    reference, case = doc["reference"], doc["case"]
    views = []
    for role_index, role in enumerate(case["roles"]):
        for kind, headings in (("source", reference["source_headers"]),
                               ("target", reference["target_headers"])):
            heading = headings[role_index]
            if not heading:
                continue
            part = _part_box(reference, heading["page"])
            if part is None:
                continue
            box = heading["box"]
            views.append({
                "id": f"GOLD-{kind}-H{role_index}", "part_id": f"GOLD-{kind}-H{role_index}",
                "page": heading["page"], "kind": "gold_header", "table_match": True,
                "caption_number": None, "part_bbox": part, "bbox": box, "read_bbox": box,
                "words": len(role.split()),
                "rows": [{"bbox": box, "cells": [{"id": f"GOLD-{kind}-H{role_index}-C",
                                                   "text": role, "box": box}]}],
            })
    return views


def gold_cells(doc):
    case, reference = doc["case"], doc["reference"]
    cells = [cell for cell in case["row"]["cells"]]
    for index, expected in enumerate(reference["expected"]):
        cells.append({"id": f"GOLD-V{index}", "text": expected["text"],
                      "value": expected["value"], "box": expected["box"]})
    return case | {"row": case["row"] | {"cells": cells}}


def run(doc):
    views = common.views_for(doc, doc["parts"])
    base = followup.nearest_before_row(doc["case"], views)
    base_result = reader._strict_result(base, doc["case"], doc["reference"])
    headers = followup.nearest_before_row(doc["case"], views + gold_header_views(doc))
    header_result = reader._strict_result(headers, doc["case"], doc["reference"])
    with_values = gold_cells(doc)
    values = followup.nearest_before_row(with_values, views)
    value_result = reader._strict_result(values, with_values, doc["reference"])
    both = followup.nearest_before_row(with_values, views + gold_header_views(doc))
    both_result = reader._strict_result(both, with_values, doc["reference"])
    return {
        "id": doc["id"], "stratum": doc["stratum"],
        "base": base_result["strict_pair"],
        "gold_headers": header_result["strict_pair"],
        "gold_values": value_result["strict_pair"],
        "gold_both": both_result["strict_pair"],
        "gold_header_value_hits": header_result["value_source_hits"],
        "gold_value_heading_hits": value_result["heading_source_hits"],
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    failures = {row["id"] for row in common.read_rows(FAILURES)}
    docs = [doc for doc in common.load_documents() if doc["id"] in failures]
    rows = [run(doc) for doc in docs]
    summary = {
        "n": len(rows),
        "base": sum(row["base"] for row in rows),
        "gold_headers": sum(row["gold_headers"] for row in rows),
        "gold_values": sum(row["gold_values"] for row in rows),
        "gold_both": sum(row["gold_both"] for row in rows),
        "by_stratum": {
            stratum: {
                "n": len(subset),
                "base": sum(row["base"] for row in subset),
                "gold_headers": sum(row["gold_headers"] for row in subset),
                "gold_values": sum(row["gold_values"] for row in subset),
                "gold_both": sum(row["gold_both"] for row in subset),
            }
            for stratum in ("missing_header", "repeated_header")
            if (subset := [row for row in rows if row["stratum"] == stratum])
        },
        "header_fixes": [row["id"] for row in rows if row["gold_headers"] and not row["base"]],
        "value_only_fixes": [row["id"] for row in rows if row["gold_values"] and not row["gold_headers"] and not row["base"]],
        "still_fail": [row["id"] for row in rows if not row["gold_both"]],
    }
    common.write_rows(args.out / "oracle_edges.jsonl", rows)
    common.write_json(args.out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()