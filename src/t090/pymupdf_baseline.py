"""Parse entire matched page windows with PyMuPDF's built-in table finder."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import pymupdf

from src.t081.pair_rules import page_lines
from src.t087 import binding, evidence
from src.t088 import reader


ROOT = Path("research/results/T090")
PREVIOUS = Path("research/results/T089")
MODES = ("lines", "text")


def enclosing(words):
    return [min(word[i] for word in words) for i in range(2)] + [max(word[i] for word in words) for i in range(2, 4)]


def cell_words(words, bbox, prefix):
    if bbox is None:
        return None
    selected = [word for word in words if evidence.contains_center(bbox, word)]
    if not selected:
        return None
    ordered = sorted(selected, key=lambda word: (round(word[1] / 2), word[0]))
    text = " ".join(word[4] for word in ordered)
    return {"id": prefix, "text": text, "value": evidence.literal(text), "box": enclosing(selected)}


def packed_row(cells, words, prefix):
    result = [cell for i, bbox in enumerate(cells) if (cell := cell_words(words, bbox, f"{prefix}C{i:02d}"))]
    return {"bbox": enclosing([item["box"] for item in result]), "cells": result} if result else None


def visual_tables(page, number, mode, target):
    words = page.get_text("words")
    lines = page_lines(page)
    records = []
    for index, table in enumerate(page.find_tables(strategy=mode).tables):
        slot = {"id": f"S{page.number+1:03d}T{index+1:02d}", "index": index, "page": page.number + 1,
                "bbox": list(table.bbox), "classification": "table"}
        visible_number, reason = evidence.table_id(slot, page, lines, number)
        if visible_number is not None and visible_number != number:
            continue
        upper = []
        reported = packed_row(table.header.cells, words, f"{slot['id']}Reported")
        if reported is not None:
            upper.append(reported)
        data = []
        for j, line in enumerate(table.rows):
            entry = packed_row(line.cells, words, f"{slot['id']}R{j+1:03d}")
            if entry is None:
                continue
            if j < 3 and not (page.number + 1 == target["page"]
                              and (pymupdf.Rect(entry["bbox"]) & pymupdf.Rect(target["bbox"])).get_area() > 0):
                upper.append(entry)
            data.append(entry)
        records.append({"id": slot["id"], "page": slot["page"], "part_bbox": slot["bbox"],
                        "caption_number": visible_number, "table_match": visible_number == number,
                        "relation_basis": reason, "rows": upper, "data": data})
    return records, len(words)


def place(case, tables):
    original = case["row"]
    physical_label = original["label_box"]
    possibilities = []
    needle = evidence.key(case["row_label"])
    for block in tables:
        if block["page"] != original["page"]:
            continue
        for row in block["data"]:
            overlap = (pymupdf.Rect(row["bbox"]) & pymupdf.Rect(physical_label)).get_area()
            if overlap <= 0 or not any(evidence.key(cell["text"]) == needle for cell in row["cells"]):
                continue
            pair = sum(cell["value"] is not None for cell in row["cells"])
            if pair < 2:
                continue
            rank = (not block["table_match"], -overlap, block["id"], row["bbox"][1])
            possibilities.append((rank, block, row))
    if not possibilities:
        return None
    _, target, row = min(possibilities, key=lambda item: item[0])
    case = case | {"row": row | {"page": target["page"]}, "target_part": {"bbox": target["part_bbox"]}}
    return case


def replay(observed, document, mode, pages):
    case = observed["case"]
    if not case.get("row"):
        return case, binding.select(case, header_views=[]), {"pages": 0, "words": 0, "tables": 0}
    target = case["row"]
    number = case["table"].split()[-1].casefold()
    all_tables, cost = [], Counter()
    for page_number in pages:
        tables, words = visual_tables(document[page_number - 1], number, mode, target)
        all_tables.extend(tables)
        cost.update(pages=1, words=words, tables=len(tables))
    candidate = place(case, all_tables)
    if candidate is None:
        return case, binding.select(case, header_views=[]), cost
    titles = [table for table in all_tables if table["page"] <= target["page"]]
    titled = []
    for view in titles:
        if view["page"] == target["page"]:
            cut = candidate["row"]["bbox"][1]
            view = view | {"rows": [r for r in view["rows"] if r["bbox"][3] <= cut + .25]}
        titled.append(view)
    return candidate, binding.select(candidate, header_views=titled), cost


def predict_document(row):
    case = row["case"]
    with pymupdf.open(case["pdf"]) as document:
        anchor = case["row"]["page"] if case["row"] else None
        pages = list(range(max(1, anchor - 2), min(len(document), anchor + 1) + 1)) if anchor else []
        native = binding.select(case, [view for view in row["views"] if view["page"] in pages])
        arms = {"native_same_window": {"decision": native, "case": {k: case[k] for k in ("id", "row", "target_part")}}}
        for mode in MODES:
            changed, result, cost = replay(row, document, mode, pages)
            arms[mode] = {"decision": result, "cost": cost,
                          "case": {key: changed[key] for key in ("id", "row", "target_part")}}
    return {"id": case["id"], "pages": pages, "arms": arms}


def run(workers, resume):
    source = ROOT / "observations.jsonl"
    destination = ROOT / "pymupdf_predictions.jsonl"
    inputs = binding.read_rows(source)
    existing = binding.read_rows(destination) if resume else []
    if [row["id"] for row in existing] != [row["id"] for row in inputs[:len(existing)]]:
        raise ValueError("Existing records differ from the frozen source order")
    with destination.open("a" if resume else "x", encoding="utf-8") as stream, ProcessPoolExecutor(workers) as pool:
        for i, row in enumerate(pool.map(predict_document, inputs[len(existing):]), len(existing) + 1):
            evidence.append(stream, row)
            if i % 50 == 0:
                print(f"{i}/{len(inputs)}", flush=True)
    binding.write_json(ROOT / "pymupdf_freeze.json", {"source": binding.digest(source), "predictions": binding.digest(destination),
                       "source_code": binding.digest(Path(__file__)), "pymupdf_version": pymupdf.__version__})


def score():
    source = ROOT / "pymupdf_predictions.jsonl"
    freeze = json.loads((ROOT / "pymupdf_freeze.json").read_text(encoding="utf-8"))
    if freeze["predictions"] != binding.digest(source):
        raise ValueError("Changed prediction file")
    reference = binding.keyed(binding.read_rows(PREVIOUS / "cohort_reference.jsonl") +
                              binding.read_rows(PREVIOUS / "cohort_remainder/cohort_reference.jsonl"))
    outputs = binding.keyed(binding.read_rows(source))
    if outputs.keys() != reference.keys():
        raise ValueError("The full-case benchmark is incomplete")
    observations = binding.keyed(binding.read_rows(ROOT / "observations.jsonl"))
    spans = binding.keyed(binding.read_rows(ROOT / "assessment/predictions.jsonl"))
    scores = []
    for row in outputs.values():
        key = row["id"]
        observation = observations[key]
        visible = [view for view in observation["views"] + spans[key]["interleaved_views"] if view["page"] in row["pages"]]
        expanded = {"decision": binding.select(observation["case"], header_views=visible), "case": observation["case"]}
        arms = {}
        for name, output in (row["arms"] | {"interleaved_same_window": expanded}).items():
            arms[name] = reader._strict_result(output["decision"], output["case"], reference[key]) | {
                "cost": output.get("cost", {})}
        scores.append({"id": key, "stratum": reference[key]["stratum"], "arms": arms})
    summary = {}
    for arm in scores[0]["arms"]:
        results = [row["arms"][arm] for row in scores]
        strict = [row["strict_pair"] for row in results]
        counts = Counter()
        for row in results:
            counts.update(row["cost"])
        summary[arm] = {"n": len(strict), "strict": sum(strict),
                        "both_values_and_physical_sources": sum(all(row["value_source_hits"]) for row in results),
                        "cost": counts}
    binding.write_rows(ROOT / "pymupdf_matched_scores.jsonl", scores)
    binding.write_json(ROOT / "pymupdf_matched_summary.json", summary)
    sources = (Path(__file__), source, ROOT / "observations.jsonl", ROOT / "assessment/predictions.jsonl")
    binding.write_json(ROOT / "pymupdf_matched_receipt.json", {str(path): binding.digest(path) for path in sources})
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("predict", "score"))
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if args.stage == "predict":
        run(args.workers, args.resume)
    else:
        score()
