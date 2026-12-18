"""Bounded native header reread from inherited table-segment geometry."""

import pymupdf

from src.t087.evidence import key, read_header


MAX_REGIONS = 4
MAX_CHAIN_STEPS = 3
MIN_X_ALIGNMENT = .70
CAPTION_PAGE_WINDOW = 4
ABOVE_POINTS = 36
BELOW_POINTS = 86
SIDE_POINTS = 6


def horizontal_alignment(left, right):
    overlap = min(left[2], right[2]) - max(left[0], right[0])
    union = max(left[2], right[2]) - min(left[0], right[0])
    return max(0, overlap) / union if union > 0 else 0


def choose_slots(case):
    """Choose plausible slots using only frozen caption and geometry metadata."""
    target = case.get("target_part")
    if not target or not case.get("row"):
        return []
    slots = [slot for slot in case.get("common", {}).get("detected_slots", [])
             if slot["id"] != target["id"] and slot["classification"] == "table"
             and (slot.get("table_match") or slot.get("caption_number") is None)]
    target_page = target["page"]
    ranks = {}

    def retain(slot, spec, tier):
        ranks.setdefault(slot["id"], ((tier, abs(slot["page"] - target_page), slot["page"], slot["id"]), slot, spec))

    retain(target, "target_segment_top", 0)
    anchors = [slot for slot in slots if slot.get("table_match")
               and abs(slot["page"] - target_page) <= CAPTION_PAGE_WINDOW
               and horizontal_alignment(slot["bbox"], target["bbox"]) >= MIN_X_ALIGNMENT]
    for slot in anchors:
        retain(slot, "matching_caption_aligned_segment", 1 if slot["page"] <= target_page else 3)

    current = target
    for _ in range(MAX_CHAIN_STEPS):
        previous = [slot for slot in slots if slot["page"] == current["page"] - 1
                    and horizontal_alignment(slot["bbox"], current["bbox"]) >= MIN_X_ALIGNMENT]
        if not previous:
            break
        current = min(previous, key=lambda slot: (not slot.get("table_match"),
                      -horizontal_alignment(slot["bbox"], current["bbox"]),
                      -slot["bbox"][3], slot["id"]))
        retain(current, "aligned_previous_page_segment", 2)

    return [(slot, basis) for _, slot, basis in sorted(ranks.values())[:MAX_REGIONS]]


def make_probe(document, case, slot, basis):
    frame = pymupdf.Rect(slot["bbox"])
    page = document[slot["page"] - 1]
    box = pymupdf.Rect(frame.x0 - SIDE_POINTS, frame.y0 - ABOVE_POINTS,
                       frame.x1 + SIDE_POINTS, min(frame.y1, frame.y0 + BELOW_POINTS)) & page.rect
    row = case["row"]
    # Never show the target numeric row again in a paid header observation.
    if slot["page"] == row["page"] and box.y0 < row["bbox"][3] and box.y1 > row["bbox"][1]:
        box.y1 = min(box.y1, row["bbox"][1] - .25)
    if box.is_empty:
        return None
    return {"id": f"{slot['id']}-route", "kind": "route_widened_header", "page": slot["page"],
            "bbox": list(box), "part_bbox": list(frame), "part_id": slot["id"], "route_basis": basis,
            "table_match": slot.get("table_match", False), "caption_number": slot.get("caption_number"),
            "role_keys": [key(role) for role in case["roles"]]}


def augment(case, document):
    """Physically read only the bounded table-top crops chosen by `choose_slots`."""
    recovered = []
    for slot, reason in choose_slots(case):
        proposal = make_probe(document, case, slot, reason)
        if proposal is None:
            continue
        view = read_header(document, proposal)
        box = view["read_bbox"]
        view["area_pt2"] = (box[2] - box[0]) * (box[3] - box[1])
        recovered.append(view)
    return recovered
