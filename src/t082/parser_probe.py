"""Measure how automatic table boxes affect continuation counting on development PDFs."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import pymupdf

from src.t053.runtime import save, sha
from src.t079.score import read_records
from src.t080 import score
from src.t081 import count_structural


STRATEGIES = {
    "lines": {"strategy": "lines"},
    "lines_strict": {"strategy": "lines_strict"},
    "text": {"strategy": "text"},
    "text_vertical_lines_horizontal": {"vertical_strategy": "text", "horizontal_strategy": "lines"},
}
THRESHOLD = 0.5


def candidate_boxes(pdf, pages, configs):
    slots = {name: [] for name in configs}
    errors = {name: [] for name in configs}
    timings = Counter()
    for number in pages:
        page = pdf[number - 1]
        for name, config in configs.items():
            start = perf_counter()
            try:
                tables = page.find_tables(**config).tables
                boxes = sorted((tuple(t.bbox) for t in tables if t.row_count >= 2 and t.col_count >= 2),
                               key=lambda bounds: (bounds[1], bounds[0], bounds[3], bounds[2]))
                slots[name].extend({"id": f"P{number:03d}S{i:02d}", "page": number, "bbox": list(box), "index": i}
                                   for i, box in enumerate(boxes))
            except (RuntimeError, ValueError) as exc:
                errors[name].append({"page": number, "error": str(exc)})
            timings[name] += perf_counter() - start
    return slots, errors, timings


def iou(a, b):
    left, right = pymupdf.Rect(a), pymupdf.Rect(b)
    shared = (left & right).get_area()
    union = left.get_area() + right.get_area() - shared
    return shared / union if union else 0.0


def matched_boxes(reference, proposed):
    scores = {gold["id"]: sorted([(iou(gold["bbox"], box["bbox"]), box["id"]) for box in proposed
                                  if box["page"] == gold["page"]], reverse=True) for gold in reference}
    linked = {}

    def match(gold_id, visited):
        for overlap, box in scores[gold_id]:
            if overlap < THRESHOLD or box in visited:
                continue
            visited.add(box)
            if box not in linked or match(linked[box], visited):
                linked[box] = gold_id
                return True
        return False

    for gold in reference:
        match(gold["id"], set())
    return {gold: box for box, gold in linked.items()}


def observe(case):
    with pymupdf.open(case["pdf"]) as document:
        proposals, errors, timings = candidate_boxes(document, case["pages"], STRATEGIES)
    visible = count_structural.public_case(case)
    gold = set(case["gold_active_slot_ids"])
    records = {}
    for name, boxes in {"reference_boxes": case["candidate_slots"], **proposals}.items():
        matches = matched_boxes(case["candidate_slots"], boxes)
        profiles = count_structural.predict(visible | {"candidate_slots": boxes})
        selected = {arm: next(row for row in profiles if row["arm"] == arm) for arm in count_structural.ARMS[:2]}
        scored = score.score_case(case, {(case["id"], arm): prediction for arm, prediction in selected.items()},
                                   count_structural.ARMS[:2])
        records[name] = {"proposed_boxes": boxes, "matches": matches, "target_covered": sorted(gold & matches.keys()),
                         "total_gold_target": len(gold), "scores": scored, "errors": errors.get(name, []),
                         "parser_seconds": round(timings[name], 6)}
    return {"id": case["id"], "candidate_pages": case["pages"], "alternatives": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-sources", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = [case for path in args.development_sources for case in read_records(path)]
    if not cases or len({case["pdf_sha256"] for case in cases}) != len(cases):
        raise ValueError("Expected distinct development PDFs")
    predictions = [observe(case) for case in cases]
    output = args.output.with_suffix(".jsonl")
    with output.open("x", encoding="utf-8") as stream:
        for result in predictions:
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
    summary = {}
    for name in ("reference_boxes", *STRATEGIES):
        per_case = [row["alternatives"][name] for row in predictions]
        summary[name] = {"box_predictions": sum(len(r["proposed_boxes"]) for r in per_case),
                         "one_to_one_matches": sum(len(r["matches"]) for r in per_case),
                         "target_slots_found": sum(len(r["target_covered"]) for r in per_case),
                         "total_target_slots": sum(r["total_gold_target"] for r in per_case),
                         "pdfs_with_all_target_slots": sum(len(r["target_covered"]) == r["total_gold_target"] for r in per_case),
                         "parser_seconds": sum(r["parser_seconds"] for r in per_case),
                         "pages_with_reported_parser_errors": sum(len(r["errors"]) for r in per_case),
                         "arms": {arm: score.summarize_arm([obs["scores"] for obs in per_case], arm)
                                  for arm in count_structural.ARMS[:2]}}
    save(args.output, {"development_pdfs": len(cases), "configurations": STRATEGIES, "match_iou": THRESHOLD,
                       "pymupdf_version": pymupdf.VersionBind, "summary": summary, "predictions_sha256": sha(output),
                       "source_sha256": {str(path): sha(path) for path in args.development_sources}})
    for name, row in summary.items():
        print(name, row["target_slots_found"], row["pdfs_with_all_target_slots"],
              {arm: result["correct"] for arm, result in row["arms"].items()}, flush=True)


if __name__ == "__main__":
    main()
