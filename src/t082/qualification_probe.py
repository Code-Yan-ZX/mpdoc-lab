"""Validation-only diagnostic for recovering literal numeric row qualifiers from PDF text."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from time import perf_counter

import pymupdf

from src.t079.cohort import Table, normalized, numerical
from src.t081.pair_candidates import digest
from src.t081.verify_sources import read_jsonl, write_text
from src.t082.cohort import OUT


EXPECTED_VALIDATION = 11
SHARED_Q_PATTERN = re.compile(r'complete entry is exactly "([^"]+)"')
PROMOTION = {"geometric_assignment_coverage": .95, "precision": .98, "recall": .98, "exact_qualifying_sets": 10}


def center(box):
    x0, y0, x1, y1 = box[:4]
    return (x0 + x1) / 2, (y0 + y1) / 2


def height(box):
    return box[3] - box[1]


def contains(box, point):
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


def seam(left, right):
    if left[3] <= right[1]:
        return (left[3] + right[1]) / 2
    return (center(left)[1] + center(right)[1]) / 2


def native_cells(words):
    # Group native words by visual y even when neighboring PDF cells have distinct text blocks.
    lines = []
    for word in sorted(words, key=lambda w: (center(w)[1], w[0])):
        if not lines or abs(center(word)[1] - center(lines[-1][0])[1]) > .4 * min(height(word), height(lines[-1][0])):
            lines.append([word])
        else:
            lines[-1].append(word)
    result = []
    for line in lines:
        segments = []
        for word in sorted(line, key=lambda w: w[0]):
            limit = max(1.7, .45 * height(word))
            if not segments or word[0] - segments[-1][-1][2] > limit:
                segments.append([word])
            else:
                segments[-1].append(word)
        for segment in segments:
            box = [min(word[0] for word in segment), min(word[1] for word in segment),
                   max(word[2] for word in segment), max(word[3] for word in segment)]
            result.append((normalized(" ".join(word[4] for word in segment)), box))
    return result


def attached_line(a, b):
    # A second nearby aligned line indicates a wrapped complete cell rather than standalone text.
    gap = max(b[1] - a[3], a[1] - b[3])
    if gap <= 0 or gap > .83 * max(height(a), height(b)):
        return False
    overlaps_x = min(a[2], b[2]) - max(a[0], b[0])
    return overlaps_x >= .5 * min(a[2] - a[0], b[2] - b[0])


def predict(public, detections):
    match = SHARED_Q_PATTERN.search(public["question"])
    if not match or numerical(match.group(1)) is None:
        raise ValueError(f"Unknown qualification syntax in {public['id']}")
    literal = normalized(match.group(1))
    by_page, groups, result = defaultdict(list), defaultdict(list), {}
    for box in detections:
        by_page[box["page"]].append(box)
    for anchor in public["rows"]:
        matches = [box for box in by_page[anchor["page"]] if contains(box["bbox"], center(anchor["bbox"]))]
        if len(matches) != 1:
            result[anchor["id"]] = {"prediction": None, "status": "no_box" if not matches else "multiple_boxes"}
        elif matches[0]["classification"] != "table":
            result[anchor["id"]] = {"prediction": None, "status": "rotated_table"}
        else:
            groups[matches[0]["id"]].append(anchor)
    by_id = {box["id"]: box for box in detections}
    with pymupdf.open(public["pdf"]) as pdf:
        for group_id, anchors in groups.items():
            detection = by_id[group_id]
            box = detection["bbox"]
            anchors.sort(key=lambda row: (center(row["bbox"])[1], center(row["bbox"])[0]))
            bounds = [max(box[1], anchors[0]["bbox"][1] - .76 * height(anchors[0]["bbox"]))]
            bounds.extend(seam(a["bbox"], b["bbox"]) for a, b in zip(anchors, anchors[1:]))
            bounds.append(min(box[3], anchors[-1]["bbox"][3] + .76 * height(anchors[-1]["bbox"])))
            native = pdf[detection["page"] - 1].get_text("words", clip=pymupdf.Rect(box))
            for i, row in enumerate(anchors):
                floor, ceiling = bounds[i:i+2]
                tokens = [word for word in native if floor <= center(word)[1] < ceiling]
                if ceiling <= floor or not tokens:
                    result[row["id"]] = {"prediction": None, "status": "empty_row_band", "table_detection": group_id}
                    continue
                cells = native_cells(tokens)
                matching = [rect for value, rect in cells if value == literal and
                            not any(attached_line(rect, other) for _, other in cells if rect is not other)]
                result[row["id"]] = {"prediction": bool(matching), "status": "assigned", "table_detection": group_id,
                                     "row_bounds_pt": [floor, ceiling], "match_boxes": matching}
    if set(result) != {row["id"] for row in public["rows"]}:
        raise ValueError("Lost a public row during qualification")
    return literal, result


def confusion(rows):
    summary = Counter()
    for row in rows:
        predicted, gold = row["prediction"], row["gold"]
        if predicted is None:
            summary["abstained_positive" if gold else "abstained_negative"] += 1
        else:
            summary[("t" if predicted == gold else "f") + ("p" if predicted else "n")] += 1
    n = sum(summary.values())
    coverage = n - summary["abstained_positive"] - summary["abstained_negative"]
    p = summary["tp"] + summary["fp"]
    r = summary["tp"] + summary["fn"] + summary["abstained_positive"]
    r_assigned = summary["tp"] + summary["fn"]
    geometric = sum(row["status"] in ("assigned", "empty_row_band") for row in rows)
    return {"rows": n, "assigned": coverage, "coverage": coverage / n if n else None,
            "geometrically_assigned": geometric, "geometric_assignment_coverage": geometric / n if n else None,
            "precision": summary["tp"] / p if p else None, "recall": summary["tp"] / r if r else None,
            "recall_given_assignment": summary["tp"] / r_assigned if r_assigned else None,
            "counts": {key: summary[key] for key in ("tp", "tn", "fp", "fn", "abstained_positive", "abstained_negative")}}


def score(case, literal, predictions):
    # Publisher semantics and known row labels are read only after predictions have been finalized.
    original = json.loads(Path(case["annotation_source"]).read_text())
    tables = {table.name: table for raw in original if (table := Table.read(raw))}
    rows = []
    for reference in case["rows"]:
        published = tables[reference["table"]]
        preceding = reference["published_row"] - 1
        merged = [cell for cell in published.cells if preceding in cell["row_nums"] and len(cell["row_nums"]) > 1]
        rows.append(dict(predictions[reference["id"]], id=reference["id"], gold=reference["qualifies"],
                         gold_scope=reference["in_scope"], row_has_merged_cell=bool(merged),
                         merged_anchor_label=any(normalized(cell["xml_text_content"]) == normalized(reference["label"]) for cell in merged),
                         merged_numeric_cell=any(normalized(cell["xml_text_content"]) == literal for cell in merged)))
    return {"id": case["id"], "qualification_literal": literal,
            "exact_qualifying_set": {r["id"] for r in rows if r["prediction"] is True} == {r["id"] for r in rows if r["gold"]},
            "rows": rows, "confusion": confusion(rows)}


def main():
    source = OUT / "count_validation.jsonl"
    detector = OUT / "table_detector_validation.jsonl"
    cases = [case for case in read_jsonl(source) if case["validation_stratum"] == "v2_literal_numeric_cell"]
    keys = {case["id"] for case in cases}
    if len(cases) != EXPECTED_VALIDATION or len(keys) != EXPECTED_VALIDATION:
        raise ValueError("Only the eleven frozen numerical validation cases are in scope")
    input_boxes = {row["id"]: row["detections"] for row in read_jsonl(detector) if row["id"] in keys}
    started = perf_counter()
    details = []
    for case in cases:
        visible = {"id": case["id"], "pdf": case["pdf"], "question": case["question"],
                   "rows": [{field: row[field] for field in ("id", "page", "bbox")} for row in case["rows"]]}
        literal, predictions = predict(visible, input_boxes[case["id"]])
        details.append(score(case, literal, predictions))
    rows = [row for case in details for row in case["rows"]]
    overview = {"all": confusion(rows), "in_scope": confusion([row for row in rows if row["gold_scope"]]),
                "out_of_scope": confusion([row for row in rows if not row["gold_scope"]]),
                "row_has_merged_cell": confusion([row for row in rows if row["row_has_merged_cell"]]),
                "merged_anchor_label": confusion([row for row in rows if row["merged_anchor_label"]]),
                "merged_numeric_cell": confusion([row for row in rows if row["merged_numeric_cell"]])}
    exact = sum(case["exact_qualifying_set"] for case in details)
    passed = (overview["all"]["geometric_assignment_coverage"] >= PROMOTION["geometric_assignment_coverage"]
              and (overview["all"]["precision"] or 0) >= PROMOTION["precision"]
              and (overview["all"]["recall"] or 0) >= PROMOTION["recall"]
              and exact >= PROMOTION["exact_qualifying_sets"])
    report = {"validation_cases": EXPECTED_VALIDATION, "promotion_thresholds": PROMOTION, "promoted": passed,
              "source_sha256": {str(source): digest(source), str(detector): digest(detector)},
              "exact_qualifying_sets": exact, "strata": overview, "assignment_statuses": Counter(row["status"] for row in rows),
              "runtime_seconds": perf_counter() - started, "cases": details}
    write_text(OUT / "qualification_probe_validation_v2.json", json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "cases"}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
