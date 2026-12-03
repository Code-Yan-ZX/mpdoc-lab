"""Rerank duplicate row anchors by observed two-role column positions."""

from itertools import permutations, product
from time import perf_counter

import pymupdf

from src.t087 import binding
from src.t088 import reader


MAX_REGIONS = 4
MAX_BACK_PAGES = 3
ABOVE_POINTS = 28
BELOW_POINTS = 64
MAX_HEADER_SEPARATION_PT = 28


def midpoint(box, axis):
    return (box[axis] + box[axis + 2]) / 2


def _header_candidates(case, hypotheses):
    first_row = min((h[1] for h in hypotheses), key=lambda row: (row["page"], row["label_box"][1]))
    page, y = first_row["page"], first_row["label_box"][1]
    slots = case.get("common", {}).get("detected_slots", [])
    eligible = [slot for slot in slots
                if page - MAX_BACK_PAGES <= slot["page"] <= page
                and (slot["page"] < page or slot["bbox"][1] < y)
                and (slot.get("table_match") or slot.get("caption_number") is None)]
    ordered = sorted(eligible, key=lambda slot: (not slot.get("table_match"), page - slot["page"],
                                                 -slot["bbox"][1], slot["id"]))
    return [(slot, y if slot["page"] == page else None) for slot in ordered[:MAX_REGIONS]]


def _read_profiles(case, document, hypotheses):
    measured = []
    for slot, cutoff in _header_candidates(case, hypotheses):
        page = document[slot["page"] - 1]
        frame = pymupdf.Rect(slot["bbox"])
        bottom = min(frame.y1, frame.y0 + BELOW_POINTS)
        if cutoff is not None:
            bottom = min(bottom, cutoff - .25)
        box = pymupdf.Rect(frame.x0, frame.y0 - ABOVE_POINTS, frame.x1, bottom) & page.rect
        if box.is_empty:
            continue
        started = perf_counter()
        words = page.get_text("words", clip=box)
        cells = reader.match_spans(words, case["roles"])
        by_role = [[cell for cell in cells if binding._label_match(role, cell["text"]) == 1]
                   for role in case["roles"]]
        pairs = [(a, b) for a, b in product(*by_role) if a["box"] != b["box"]
                 and abs(midpoint(a["box"], 1) - midpoint(b["box"], 1)) <= MAX_HEADER_SEPARATION_PT]
        candidate = min(pairs, key=lambda pair: (max(cell["box"][3] for cell in pair),
                        abs(midpoint(pair[0]["box"], 1) - midpoint(pair[1]["box"], 1)),
                        tuple(cell["box"][0] for cell in pair)), default=None)
        measured.append({"id": slot["id"], "page": slot["page"], "bbox": list(box),
                         "part_bbox": list(frame), "page_width": page.rect.width, "words": len(words),
                         "seconds": perf_counter() - started, "table_match": slot.get("table_match", False),
                         "headers": [{"box": cell["box"], "text": cell["text"]} for cell in candidate]
                         if candidate else []})
        if candidate:
            break
    return measured


def _edge_cost(header, cell, template, slot, width):
    # Numeric values may use left, center or right alignment. The physical and
    # segment-relative positions give separate signals when column widths drift.
    head = header["box"]
    value = cell["box"]
    head_marks = (head[0], midpoint(head, 0), head[2])
    cell_marks = (value[0], midpoint(value, 0), value[2])
    reference_frame = template["part_bbox"]
    target_frame = slot["bbox"]
    reference_width = reference_frame[2] - reference_frame[0]
    target_width = target_frame[2] - target_frame[0]
    costs = []
    for h, c in zip(head_marks, cell_marks, strict=True):
        physical = abs(h / template["page_width"] - c / width)
        relative = abs((h - reference_frame[0]) / reference_width - (c - target_frame[0]) / target_width)
        costs.append(.75 * physical + .25 * relative)
    return min(costs)


def _pair_cost(document, hypothesis, template):
    slot, row, _ = hypothesis
    values = [cell for cell in row["cells"] if cell["value"] is not None]
    if not template or len(values) < 2 or slot["bbox"][2] <= slot["bbox"][0]:
        return None, None
    page = document[row["page"] - 1]
    headers = template["headers"]

    def cost(pair):
        return sum(_edge_cost(head, cell, template, slot, page.rect.width)
                   for head, cell in zip(headers, pair, strict=True))

    result = min(permutations(values, 2), key=lambda pair: (round(cost(pair), 10),
                                                          tuple(cell["id"] for cell in pair)))
    return cost(result), [cell["id"] for cell in result]


def rank(case, document, hypotheses, *, audit=None):
    """Return original hypotheses, optionally with measured read and ranking diagnostics."""
    if len(hypotheses) <= 1:
        if audit is not None:
            audit.update({"reads": [], "order": [], "template_id": None})
        return hypotheses
    reads = _read_profiles(case, document, hypotheses)
    template = next((item for item in reads if item["headers"]), None)
    results = [_pair_cost(document, hypothesis, template) for hypothesis in hypotheses]
    order = sorted(range(len(hypotheses)), key=lambda index: (results[index][0] is None,
                   round(results[index][0] or 0, 8), index))
    if audit is not None:
        audit.update({"reads": reads, "template_id": template["id"] if template else None,
                      "order": [{"page": hypotheses[i][1]["page"], "row_box": hypotheses[i][1]["bbox"],
                                 "source_track_cost": results[i][0], "proposed_pair": results[i][1]}
                                for i in order]})
    return [hypotheses[i] for i in order]
