"""Recover a missing automatic target row by literal row-label search, then rebind."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys

import pymupdf

from src.t087 import binding, evidence
from src.t088 import reader
from src.t091 import common
from src.t092 import study

EVIDENCE = Path("/DataDisk2/yzx/doct/artifacts/T095/evidence_auto")
OUT = Path("research/results/T096")
REFS = (Path("research/results/T093_fresh/cohort_reference.jsonl"),
        Path("research/results/T094_val/cohort_reference.jsonl"))
AUTO_SCORES = Path("research/results/T095/auto_observations/scores.jsonl")


def cells_from(words):
    ordered = sorted(words, key=lambda word: word[0])
    groups, current = [], []
    for word in ordered:
        if current:
            gap = word[0] - current[-1][2]
            if gap > max(4.0, 0.8 * min(word[3] - word[1], current[-1][3] - current[-1][1])):
                groups.append(current)
                current = []
        current.append(word)
    if current:
        groups.append(current)
    cells = []
    for index, group in enumerate(groups):
        text = " ".join(word[4] for word in group)
        cells.append({
            "id": f"R{index:02d}", "text": text, "value": evidence.literal(text),
            "box": [min(word[0] for word in group), min(word[1] for word in group),
                    max(word[2] for word in group), max(word[3] for word in group)],
        })
    return cells


def _row_band(page, y0, y1):
    bounds = pymupdf.Rect(0, y0 - 5, page.rect.x1, y1 + 5)
    return [word for word in page.get_text("words", clip=bounds)]


def _candidate(method, page_no, rect, words, matched):
    cells = cells_from(words)
    numeric = sum(cell["value"] is not None for cell in cells)
    if numeric < 2:
        return None
    return {"method": method, "page": page_no, "label_box": list(rect),
            "row_bbox": [min(word[0] for word in words), min(word[1] for word in words),
                         max(word[2] for word in words), max(word[3] for word in words)],
            "cells": cells, "numeric": numeric, "matched_tokens": matched}


def candidates(case, document):
    label = case["row_label"]
    tokens = [token for token in re.findall(r"[A-Za-z0-9]+", label) if len(token) >= 2]
    output = []
    for page_no in range(1, len(document) + 1):
        page = document[page_no - 1]
        for rect in page.search_for(label):
            if rect.x0 > 0.4 * page.rect.x1:
                continue
            candidate = _candidate("exact", page_no, rect, _row_band(page, rect.y0, rect.y1), len(tokens))
            if candidate:
                output.append(candidate)
        if not tokens:
            continue
        hits = []
        for token in dict.fromkeys(tokens):
            for rect in page.search_for(token):
                hits.append((token, rect))
        lines = []
        for token, rect in sorted(hits, key=lambda item: (item[1].y0, item[1].x0)):
            for line in lines:
                if abs((line[0][1].y0 + line[0][1].y1) / 2 - (rect.y0 + rect.y1) / 2) <= 3:
                    line.append((token, rect))
                    break
            else:
                lines.append([(token, rect)])
        for line in lines:
            matched = {token for token, _ in line}
            if len(matched) < 2:
                continue
            box = pymupdf.Rect(line[0][1])
            for _, rect in line[1:]:
                box |= rect
            if box.x0 > 0.4 * page.rect.x1:
                continue
            candidate = _candidate("tokens", page_no, box, _row_band(page, box.y0, box.y1), len(matched))
            if candidate:
                output.append(candidate)
    return output


def build_document(case, reference, views):
    groups = defaultdict(list)
    for view in views:
        if view.get("rows"):
            groups[view["part_id"]].append(view)
    parts = sorted(groups)
    meta = {part: common._part_meta(groups[part]) for part in parts}
    return {"id": case["id"], "partition": "fresh", "stratum": reference["stratum"],
            "case": case, "reference": reference, "groups": {part: groups[part] for part in parts},
            "parts": parts, "meta": meta, "full_views": views}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cases = common.keyed(common.read_rows(EVIDENCE / "evidence.jsonl"))
    views = common.keyed(common.read_rows(EVIDENCE / "header_views.jsonl"))
    references = common.keyed(row for path in REFS for row in common.read_rows(path))
    no_row = [ident for ident, case in cases.items() if not case.get("row")]
    rows = []
    for ident in no_row:
        case, reference = cases[ident], references[ident]
        with pymupdf.open(case["pdf"]) as document:
            found = candidates(case, document)
            page_rect = document[0].rect if found else None
        if not found:
            rows.append({"id": ident, "stratum": reference["stratum"], "found": False,
                         "base": False, "repair": False, "method": None})
            continue
        best = max(found, key=lambda item: (item["matched_tokens"], item["numeric"] >= 2,
                                            -item["page"], item["numeric"]))
        row = {"page": best["page"], "bbox": best["row_bbox"], "label_box": best["label_box"],
               "cells": best["cells"]}
        target = {"id": f"P{best['page']:03d}S00", "page": best["page"],
                  "bbox": [0, 0, page_rect.x1, page_rect.y1], "classification": "table"}
        recovered = case | {"row": row, "target_part": target}
        doc = build_document(recovered, reference, views[ident]["views"])
        base = {"strict": False}
        try:
            repair = study.repair(doc)
            status = "ready"
        except Exception as error:
            repair = {"repaired": {"strict": False}, "triggers": [], "actions": {"added_words": 0}}
            status = f"error:{type(error).__name__}"
        rows.append({
            "id": ident, "stratum": reference["stratum"], "found": True, "method": best["method"],
            "page": best["page"], "reference_page": reference["row"]["page"],
            "page_match": best["page"] == reference["row"]["page"],
            "numeric": best["numeric"], "candidates": len(found), "status": status,
            "base": False, "repair": repair["repaired"]["strict"],
            "triggers": repair["triggers"], "added_words": repair["actions"].get("added_words", 0),
            "value_hits": repair["repaired"].get("value_hits"),
            "heading_hits": repair["repaired"].get("heading_hits"),
        })
    common.write_rows(args.out / "row_repair.jsonl", rows)
    auto = common.read_rows(AUTO_SCORES)
    auto_ids = {row["id"] for row in auto}
    no_row_ids = set(no_row)
    assert auto_ids | no_row_ids == set(cases) and not (auto_ids & no_row_ids)
    combined_full = sum(row["full"]["strict"] for row in auto)
    combined_repair = sum(row["repair"]["strict"] for row in auto)
    recovered = sum(bool(row.get("repair")) for row in rows)
    summary = {
        "n": len(cases), "no_auto_row": len(no_row),
        "row_found": sum(row["found"] for row in rows),
        "row_page_match": sum(bool(row.get("page_match")) for row in rows),
        "row_recovered_strict": recovered,
        "auto_full": combined_full, "auto_repair": combined_repair,
        "end_to_end_full": combined_full,
        "end_to_end_repair": combined_repair + recovered,
        "end_to_end_rate": round((combined_repair + recovered) / len(cases), 4),
        "rows": rows,
    }
    common.write_json(args.out / "summary.json", summary)
    print(json.dumps({key: summary[key] for key in ("n", "no_auto_row", "row_found", "row_page_match",
                                                     "row_recovered_strict", "auto_full", "auto_repair",
                                                     "end_to_end_full", "end_to_end_repair", "end_to_end_rate")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()