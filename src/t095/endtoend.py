"""End-to-end auto-row evaluation of the frozen T091/T092 policies on fresh 112."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import pymupdf

from src.t087 import binding
from src.t088 import reader
from src.t090 import followup
from src.t091 import acquire, common
from src.t092 import study

EVIDENCE = Path("/DataDisk2/yzx/doct/artifacts/T095/evidence_auto")
OUT = Path("research/results/T095")
REFS = (Path("research/results/T093_fresh/cohort_reference.jsonl"),
        Path("research/results/T094_val/cohort_reference.jsonl"))


def load_documents():
    evidence = common.keyed(common.read_rows(EVIDENCE / "evidence.jsonl"))
    views = common.keyed(common.read_rows(EVIDENCE / "header_views.jsonl"))
    references = common.keyed(row for path in REFS for row in common.read_rows(path))
    documents = []
    for ident, case in evidence.items():
        reference = references[ident]
        groups = defaultdict(list)
        for view in views[ident]["views"]:
            if view.get("rows"):
                groups[view["part_id"]].append(view)
        parts = sorted(groups)
        meta = {part: common._part_meta(groups[part]) for part in parts}
        documents.append({"id": ident, "partition": "fresh", "stratum": reference["stratum"],
                          "case": case, "reference": reference,
                          "groups": {part: groups[part] for part in parts}, "parts": parts, "meta": meta,
                          "full_views": views[ident]["views"]})
    return documents


def row_audit(doc):
    case, reference = doc["case"], doc["reference"]
    row = case.get("row")
    if not row:
        return {"row_present": False, "page_match": False, "iou": 0.0, "cells_in_pool": 0}
    page_match = row["page"] == reference["row"]["page"]
    iou = binding.iou(row["bbox"], reference["row"]["bbox"])
    cells = {cell["value"][0] for cell in row.get("cells", []) if isinstance(cell.get("value"), list)}
    expected = {item["value"][0] for item in reference["expected"]}
    return {"row_present": True, "page_match": page_match, "iou": round(iou, 4),
            "expected_values_in_pool": len(expected & cells)}


def summary(rows):
    result = {"n": len(rows)}
    for name in ("full", "cert", "repair"):
        result[name] = sum(row[name]["strict"] for row in rows)
    result["row_present"] = sum(row["row_audit"]["row_present"] for row in rows)
    result["row_page_match"] = sum(row["row_audit"]["page_match"] for row in rows)
    result["row_iou_50"] = sum(row["row_audit"]["iou"] >= 0.5 for row in rows)
    result["both_values_in_pool"] = sum(row["row_audit"].get("expected_values_in_pool") == 2 for row in rows)
    result["wins"] = sum(row["repair"]["strict"] and not row["full"]["strict"] for row in rows)
    result["losses"] = sum(row["full"]["strict"] and not row["repair"]["strict"] for row in rows)
    result["triggered"] = sum(bool(row["triggers"]) for row in rows)
    result["added_words"] = sum(row["actions"]["added_words"] for row in rows)
    result["by_stratum"] = {}
    for stratum in ("missing_header", "repeated_header"):
        subset = [row for row in rows if row["stratum"] == stratum]
        result["by_stratum"][stratum] = {
            "n": len(subset), "full": sum(row["full"]["strict"] for row in subset),
            "repair": sum(row["repair"]["strict"] for row in subset),
            "row_page_match": sum(row["row_audit"]["page_match"] for row in subset),
            "both_values_in_pool": sum(row["row_audit"].get("expected_values_in_pool") == 2 for row in subset),
        }
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    docs = load_documents()
    rows = []
    for doc in docs:
        if not doc["case"].get("row") or not doc["case"].get("target_part") or not doc["parts"]:
            rows.append({
                "id": doc["id"], "stratum": doc["stratum"], "row_audit": row_audit(doc),
                "full": {"strict": False, "value_hits": False, "heading_hits": False, "cost": 0},
                "cert": {"strict": False, "cost": 0},
                "repair": {"strict": False, "value_hits": False, "heading_hits": False, "cost": 0},
                "triggers": [], "actions": {"added_words": 0},
            })
            continue
        full = acquire.full(doc)
        cert = acquire.certificate_stop(doc, 0.05, "upstream")
        repair = study.repair(doc)
        rows.append({
            "id": doc["id"], "stratum": doc["stratum"],
            "row_audit": row_audit(doc),
            "full": {"strict": full["strict"], "value_hits": full["value_hits"],
                     "heading_hits": full["heading_hits"], "cost": full["cost"]},
            "cert": {"strict": cert["strict"], "cost": cert["cost"]},
            "repair": {"strict": repair["repaired"]["strict"],
                       "value_hits": repair["repaired"]["value_hits"],
                       "heading_hits": repair["repaired"]["heading_hits"],
                       "cost": repair["repaired"]["cost"]},
            "triggers": repair["triggers"], "actions": repair["actions"],
        })
    common.write_rows(args.out / "endtoend_scores.jsonl", rows)
    common.write_json(args.out / "endtoend_summary.json", summary(rows))
    print(json.dumps(summary(rows), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()