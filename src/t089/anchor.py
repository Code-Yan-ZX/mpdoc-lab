"""Recover physical table rows using observed labels and document geometry."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import pymupdf

from src.t081.pair_rules import CAPTION, CONTINUED, normalize, page_lines
from src.t087 import binding, evidence


OUT = Path("research/results/T089")
SUPPORTED_CLASSES = {"table", "table rotated"}
EDGE_SLACK = 8
CONTEXT_PAGE_WINDOW = 4
MIN_X_OVERLAP = .75
LABEL_STRENGTH = {"line_exact": 4, "wrapped_exact": 3, "line_prefix": 2, "native_search": 1}


def _center(box, axis):
    return (box[axis] + box[axis + 2]) / 2


def _combine(boxes):
    return [min(box[i] for box in boxes) for i in range(2)] + [max(box[i] for box in boxes) for i in range(2, 4)]


def _all_slots(case):
    return [slot for slot in case.get("common", {}).get("detected_slots", [])
            if slot["classification"] in SUPPORTED_CLASSES]


def _wrapped_label_mentions(case, document):
    wanted = evidence.key(case["row_label"])
    if len(wanted) < 8:
        return []
    matches = []
    for page_index, page in enumerate(document, 1):
        if page.rotation:
            continue
        lines = sorted(page_lines(page), key=lambda line: (line.box[1], line.box[0]))
        for index, first in enumerate(lines):
            prefix = evidence.key(first.text)
            if not prefix or prefix == wanted or not wanted.startswith(prefix):
                continue
            chain = [first]
            for second in lines[index + 1:]:
                previous = chain[-1]
                gap = second.box[1] - previous.box[3]
                if gap > 1.3 * max(previous.box[3] - previous.box[1], 4):
                    break
                if gap < -1.5 or abs(second.box[0] - first.box[0]) > 5:
                    continue
                suffix = evidence.key(second.text)
                if not suffix or not wanted.startswith(prefix + suffix):
                    continue
                prefix += suffix
                chain.append(second)
                if prefix == wanted:
                    matches.append((page_index, _combine([line.box for line in chain]), "wrapped_exact"))
                    break
                if len(chain) == 3:
                    break
    return matches


def _mentions(case, document):
    anchors = list(case.get("common", {}).get("row_mentions", []))
    if not any(kind == "line_exact" for _, _, kind in anchors):
        anchors.extend(_wrapped_label_mentions(case, document))
    unique = {}
    for page, box, kind in anchors:
        signature = (page, *[round(point, 1) for point in box])
        previous = unique.get(signature)
        if previous is None or LABEL_STRENGTH.get(kind, 0) > LABEL_STRENGTH.get(previous[2], 0):
            unique[signature] = (page, box, kind)
    return list(unique.values())


def _ext_distance(slot, box):
    x = _center(box, 0)
    y = _center(box, 1)
    x0, y0, x1, y1 = slot["bbox"]
    return max(x0 - x, x - x1, 0), max(y0 - y, y - y1, 0)


def _named_captions(page):
    captions = []
    for line in page_lines(page):
        text = normalize(line.text)
        match = CAPTION.match(text)
        if match is None:
            continue
        suffix = text[match.end(1):]
        if suffix.lstrip().startswith((":", ".")) or CONTINUED.match(suffix):
            captions.append((match.group(1), line.box))
    return captions


def _caption_for_anchor(captions, native_box, number):
    compatible = [
        (max(0, box[1] - native_box[3], native_box[1] - box[3]), token, box)
        for token, box in captions
        if evidence.normalized_alignment(native_box, box) >= .20
    ]
    if not compatible:
        return 0, None
    nearest, token, box = min(compatible)
    if any(distance <= nearest + 8 and other != token for distance, other, _ in compatible):
        return 0, None
    return (1 if token == number else -1), (token, box)


def _native_row(page, anchor_box):
    y_margin = min(12, max(3, (anchor_box[3] - anchor_box[1]) * .7))
    band = pymupdf.Rect(page.rect.x0, anchor_box[1] - y_margin, page.rect.x1, anchor_box[3] + y_margin)
    raw = page.get_text("words", clip=band & page.rect)
    rows = evidence.row_groups(raw, "R")
    anchored = [row for row in rows
                if row["bbox"][3] > anchor_box[1] and row["bbox"][1] < anchor_box[3]
                and sum(cell["value"] is not None for cell in row["cells"]) >= 2]
    if not anchored:
        return None
    return min(anchored, key=lambda row: (abs(_center(row["bbox"], 1) - _center(anchor_box, 1)),
                                         -sum(cell["value"] is not None for cell in row["cells"])))


def _frame(slots, page, page_number, anchor_box, row_box):
    on_page = []
    neighboring = []
    for slot in slots:
        box = slot["bbox"]
        if evidence.normalized_alignment(box, row_box) < MIN_X_OVERLAP:
            continue
        dx, dy = _ext_distance(slot, anchor_box)
        distance = abs(slot["page"] - page_number)
        if not distance and dx <= EDGE_SLACK and dy <= EDGE_SLACK:
            on_page.append((not slot.get("table_match", False), dy, dx, -slot["score"], slot["id"], slot))
        if distance and distance <= CONTEXT_PAGE_WINDOW:
            neighboring.append((not slot.get("table_match", False), distance,
                                -evidence.normalized_alignment(box, row_box), slot["id"], slot))
    if on_page:
        source = min(on_page)[-1]
        expected = _combine([source["bbox"], row_box])
        reason = ("rotated_detector_label_with_horizontal_native_words"
                  if source["classification"] == "table rotated" else
                  "native_row_within_detector_frame" if _ext_distance(source, anchor_box) == (0, 0)
                  else "native_row_within_detector_frame_margin")
        return source | {"bbox": list(pymupdf.Rect(expected) & page.rect)}, reason

    basis = min(neighboring)[-1] if neighboring else None
    observed = pymupdf.Rect(row_box)
    if basis:
        observed.x0 = min(observed.x0, basis["bbox"][0])
        observed.x1 = max(observed.x1, basis["bbox"][2])
    observed.y0 -= 8
    observed.y1 += 8
    virtual = {"id": f"P{page_number:03d}A{round(_center(row_box, 1) * 10):04d}", "page": page_number,
               "index": 0, "bbox": list(observed & page.rect), "classification": "table",
               "table_match": False, "caption_number": None, "score": 0.0,
               "frame_source_id": basis["id"] if basis else None}
    return virtual, "exact_native_row_with_neighbor_frame" if basis else "exact_native_row_without_detector"


def _stable_row(row, page, label_box):
    return row | {"page": page, "label_box": label_box,
                  "cells": [cell | {"id": f"C{index:02d}"} for index, cell in enumerate(row["cells"], 1)]}


def locate(case, document):
    """Return ranked (frame, row, reason) hypotheses derived from public observations."""
    slots = _all_slots(case)
    expected_table = case["table"].split()[-1].casefold()
    old_row = case.get("row")
    old_slot = case.get("target_part")
    candidates = {}
    page_captions = {}
    for page_number, anchor_box, label_kind in _mentions(case, document):
        if page_number not in page_captions:
            page_captions[page_number] = _named_captions(document[page_number - 1])
        page = document[page_number - 1]
        row = _native_row(page, anchor_box)
        if row is None:
            continue
        slot, reason = _frame(slots, page, page_number, anchor_box, row["bbox"])
        if not slot["score"] and label_kind not in ("line_exact", "wrapped_exact", "native_search"):
            continue
        caption_signal, caption = _caption_for_anchor(page_captions[page_number], row["bbox"], expected_table)
        known_title = slot.get("caption_number")
        if known_title is not None:
            caption_signal = 2 if known_title == expected_table else -2
        elif caption is not None:
            slot = slot | {"caption_number": caption[0], "table_match": caption_signal > 0,
                           "relation_basis": "named_caption_nearest_native_row"}
        new_row = _stable_row(row, page_number, anchor_box)
        key = (new_row["page"], round(new_row["bbox"][1], 1))
        agrees_old = bool(old_row and old_row["page"] == new_row["page"]
                          and abs(old_row["bbox"][1] - new_row["bbox"][1]) <= 1)
        ranking = (-caption_signal, -LABEL_STRENGTH.get(label_kind, 0), not agrees_old,
                   slot["score"] == 0, page_number, new_row["bbox"][1], slot["id"])
        if key not in candidates or ranking < candidates[key][0]:
            candidates[key] = (ranking, slot, new_row, f"{reason}:{label_kind}")
    if old_slot is not None and old_row is not None:
        old_key = (old_row["page"], round(old_row["bbox"][1], 1))
        previous = candidates.get(old_key)
        if previous and not previous[3].startswith("native_row_within_detector_frame_margin"):
            rank, *_ = previous
            old_numbers = sum(cell["value"] is not None for cell in old_row["cells"])
            new_numbers = sum(cell["value"] is not None for cell in previous[2]["cells"])
            if old_numbers >= new_numbers:
                candidates[old_key] = (rank, old_slot, old_row, "legacy_located_row")
        elif previous is None:
            rank = (-int(old_slot.get("table_match", False)), -1, False, False, old_row["page"],
                    old_row["bbox"][1], old_slot["id"])
            candidates[old_key] = (rank, old_slot, old_row, "legacy_located_row")
    return [entry[1:] for entry in sorted(candidates.values(), key=lambda item: item[0])]


def _cases(folder):
    return binding.read_rows(folder / "evidence.jsonl")


def run(inputs, reference):
    started = perf_counter()
    cases = _cases(inputs)
    OUT.mkdir(exist_ok=True, parents=True)
    binding.write_json(OUT / "anchor_freeze.json", {
        "reader_sha256": binding.digest(Path(__file__)), "public_evidence_sha256": binding.digest(inputs / "evidence.jsonl"),
        "baseline": "cached T088 row", "candidate": "native label anchor with bounded frame inference and caption ranking",
        "rotated_detector_words": "horizontal PDF line verified independently of region class",
        "numeric_metric": "two values and their one-based physical source frames, IoU at least .5",
    })
    predictions = []
    for case in cases:
        if evidence.sha(case["pdf"]) != case["pdf_sha256"]:
            raise ValueError(f"Source changed {case['id']}")
        with pymupdf.open(case["pdf"]) as document:
            alternatives = locate(case, document)
        predictions.append({"id": case["id"], "legacy": case["row"], "alternatives": [
            {"slot": frame, "row": row, "reason": reason} for frame, row, reason in alternatives
        ]})
    path = OUT / "anchor_predictions.jsonl"
    binding.write_rows(path, predictions)
    refs = binding.keyed(binding.read_rows(reference))
    scores, counts = [], Counter()
    for record in predictions:
        ref = refs[record["id"]]
        before = all(binding.oracle_in_pool({"id": record["id"], "row": record["legacy"]}, ref["expected"]))
        options = [all(binding.oracle_in_pool({"id": record["id"], "row": item["row"]}, ref["expected"]))
                   for item in record["alternatives"]]
        first = bool(options and options[0])
        counts.update(baseline=before, recovered_top_ranked=first, candidates_oracle=any(options),
                      wins=first and not before, losses=before and not first)
        scores.append({"id": record["id"], "baseline": before, "top_ranked": first, "alternatives": options})
    binding.write_rows(OUT / "anchor_scores.jsonl", scores)
    binding.write_json(OUT / "anchor_summary.json", {
        "scores": counts, "cases": len(predictions), "seconds": perf_counter() - started,
        "prediction_sha256": binding.digest(path), "model_calls": 0,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("research/results/T088/independent_inputs"))
    parser.add_argument("--reference", type=Path, default=Path("research/results/T088/cohort_reference.jsonl"))
    args = parser.parse_args()
    run(args.input, args.reference)
