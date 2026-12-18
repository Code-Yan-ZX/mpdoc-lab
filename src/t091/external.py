"""Small independent checks of the T091 policy on the T090 external cohorts."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from src.t088 import reader
from src.t091 import acquire, common, identify

BUDGET = Path("research/results/T090/upstream_budget_validation")
MISSING = Path("research/results/T090/transfer_missing")


def _rebuild(case, reference, views, ident, stratum):
    groups = defaultdict(list)
    for view in views:
        if view.get("rows"):
            groups[view["part_id"]].append(view)
    parts = sorted(groups)
    meta = {part: common._part_meta(groups[part]) for part in parts}
    return {
        "id": ident,
        "partition": "external",
        "stratum": stratum,
        "case": case,
        "reference": reference,
        "groups": {part: groups[part] for part in parts},
        "parts": parts,
        "meta": meta,
    }


def _target(case, reference):
    row = reference["row"]
    slots = [slot for slot in case.get("common", {}).get("detected_slots", []) if slot["page"] == row["page"]]
    if slots:
        def overlap(slot):
            a, b = slot["bbox"], row["bbox"]
            return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
        return max(slots, key=overlap)
    part = next(item for item in reference["parts"] if item["page"] == row["page"])
    return {"id": f"P{row['page']:03d}S00", "page": row["page"], "bbox": part["bbox"],
            "classification": "table", "table_match": True, "caption_number": None}


def load_budget():
    references = common.keyed(common.read_rows(BUDGET / "cohort_reference.jsonl"))
    documents = []
    for observation in common.read_rows(BUDGET / "observations.jsonl"):
        reference = references[observation["id"]]
        case = dict(observation["case"])
        row = reference["row"]
        case["row"] = {
            "page": row["page"], "bbox": row["bbox"], "label_box": row["label_bbox"],
            "cells": [{"id": f"E{index}", "text": item["text"], "value": item["value"], "box": item["box"]}
                      for index, item in enumerate(reference["expected"])],
        }
        case["target_part"] = _target(case, reference)
        views = list(observation["views"]) + list(observation.get("spans", []))
        documents.append(_rebuild(case, reference, views, observation["id"], reference["stratum"]))
    return documents


def load_missing():
    references = common.keyed(common.read_rows(MISSING / "cohort_reference.jsonl"))
    documents = []
    for observation in common.read_rows(MISSING / "observations.jsonl"):
        reference = references[observation["id"]]
        case = observation["case"]
        if not case.get("row") or not case.get("target_part"):
            continue
        views = list(observation["views"]) + list(observation.get("interleaved_views", []))
        documents.append(_rebuild(case, reference, views, observation["id"], reference["stratum"]))
    return documents


def evaluate(documents, tau=0.05):
    rows = []
    for doc in documents:
        records = {"id": doc["id"], "stratum": doc["stratum"], "n_parts": len(doc["parts"]),
                   "parts": [{"part_id": part, **doc["meta"][part]} for part in doc["parts"]]}
        for name, record in (
            ("full", acquire.full(doc)),
            ("cert", acquire.certificate_stop(doc, tau, "upstream")),
            ("fixed_1", acquire.fixed(doc, 1)),
            ("fixed_2", acquire.fixed(doc, 2)),
        ):
            records[name] = {key: record[key] for key in ("strict", "value_hits", "heading_hits", "cost",
                                                           "n_parts", "correspondence", "margin", "certified")}
        rows.append(records)
    return rows


def summarize(rows):
    summary = {"n": len(rows), "policies": {}}
    for name in ("full", "cert", "fixed_1", "fixed_2"):
        summary["policies"][name] = {
            "strict": sum(row[name]["strict"] for row in rows),
            "value": sum(row[name]["value_hits"] for row in rows),
            "heading": sum(row[name]["heading_hits"] for row in rows),
            "mean_cost": round(sum(row[name]["cost"] for row in rows) / len(rows), 2),
            "mean_parts": round(sum(row[name]["n_parts"] for row in rows) / len(rows), 2),
            "certified": sum(row[name]["certified"] for row in rows),
        }
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cohort", choices=("budget", "missing"))
    cli.add_argument("--out", type=Path, default=Path("research/results/T091/external"))
    args = cli.parse_args()
    documents = load_budget() if args.cohort == "budget" else load_missing()
    rows = evaluate(documents)
    args.out.mkdir(parents=True, exist_ok=True)
    common.write_rows(args.out / f"{args.cohort}_scores.jsonl", rows)
    common.write_json(args.out / f"{args.cohort}_summary.json", summarize(rows))
    print(json.dumps(summarize(rows), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()