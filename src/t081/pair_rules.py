"""Phase B CPU controls using visible boxes and native original-PDF text."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re
from time import perf_counter
import unicodedata

import pymupdf

from src.t053.runtime import sha


ARMS = ("position", "caption_conflict", "geometry_header", "caption_geometry_header")
WINDOWS = ("positive", "hard_terminal_negative")
CAPTION = re.compile(r"^table\s+([a-z]*\d+[a-z]?)(?!\w)(?:\s|[.:]|$)(.*)$", re.I)
CONTINUED = re.compile(r"^\s*[.:(–-]*\s*cont(?:inued)?\b", re.I)
PROSE_VERB = re.compile(r"^\s+(?:shows?|lists?|provides?|presents?|summarizes?|reports?|compares?|illustrates?)\b", re.I)
HEADER_TOKEN = re.compile(r"[^\W\d_]+", re.UNICODE)
GENERIC = set("a an and at by for from in is n no of on or p sd se the to total was with".split())
SCORE_MINIMUM = 0.63


@dataclass(frozen=True)
class Line:
    text: str
    box: tuple


@dataclass(frozen=True)
class Slot:
    id: str
    index: int
    box: tuple
    page_size: tuple
    header: frozenset
    caption: dict | None


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def read_cases(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def page_lines(page):
    flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    blocks = page.get_text("dict", flags=flags)["blocks"]
    return [Line("".join(span["text"] for span in line["spans"]).strip(), tuple(line["bbox"]))
            for block in blocks if block["type"] == 0 for line in block["lines"]
            if line.get("dir", (1, 0))[0] > 0.98]


def horizontal_intersection(left, right):
    return max(0.0, min(left[2], right[2]) - max(left[0], right[0]))


def caption_for(box, lines):
    """Attach only a local above-box or top-edge caption, rejecting competing labels."""
    candidates = []
    for line in lines:
        normalized = normalize(line.text)
        match = CAPTION.match(normalized)
        if match is None:
            continue
        label = match.group(1).casefold()
        after_number = normalized[match.end(1):]
        if PROSE_VERB.match(after_number):
            continue
        left, top, right, bottom = line.box
        distance = box[1] - bottom
        if not -12 <= distance <= 58 or top > box[1] + 3:
            continue
        if horizontal_intersection(box, line.box) < 0.55 * (right - left):
            continue
        # Above-box labels outrank embedded mentions. Use local x distance only as a tie break.
        rank = abs(distance) + (4 if distance < 0 else 0) + 0.08 * abs(left - box[0])
        candidates.append((rank, label, bool(CONTINUED.match(after_number)), line.box))
    if not candidates:
        return None
    candidates.sort()
    best = candidates[0]
    if any(candidate[0] <= best[0] + 8 and candidate[1] != best[1] for candidate in candidates[1:]):
        return None
    return {"number": best[1], "continued": best[2], "bbox": [round(v, 3) for v in best[3]]}


def visible_header(page, box):
    x0, y0, x1, y1 = box
    band = pymupdf.Rect(x0, y0, x1, y0 + min(58, 0.30 * (y1 - y0)))
    text = page.get_text("text", clip=band)
    tokens = (token for token in HEADER_TOKEN.findall(normalize(text)) if len(token) >= 3)
    return frozenset(token for token in tokens if token not in GENERIC and token not in {"table", "continued"})


def visible_slot(raw, pdf, line_cache):
    page_number = raw["page"]
    if page_number not in line_cache:
        page = pdf[page_number - 1]
        line_cache[page_number] = (page, page_lines(page))
    page, lines = line_cache[page_number]
    box = tuple(raw["bbox"])
    return Slot(raw["id"], raw["index"], box, (page.rect.width, page.rect.height), visible_header(page, box),
                caption_for(box, lines))


def features(left, right):
    lbox = tuple(left.box[i] / left.page_size[i % 2] for i in range(4))
    rbox = tuple(right.box[i] / right.page_size[i % 2] for i in range(4))
    overlap = horizontal_intersection(lbox, rbox)
    union = max(lbox[2], rbox[2]) - min(lbox[0], rbox[0])
    column_position = overlap / union if union else 0.0
    shared = left.header & right.header
    words = left.header | right.header
    header_overlap = len(shared) / len(words) if words else 0.0
    page_edges = (lbox[3] + 1 - rbox[1]) / 2
    conflict = bool(left.caption and right.caption and left.caption["number"] != right.caption["number"])
    same_caption = bool(left.caption and right.caption and left.caption["number"] == right.caption["number"])
    continuation_caption = bool(right.caption and right.caption["continued"])
    geometry_score = 0.55 * column_position + 0.30 * header_overlap + 0.15 * page_edges
    caption_score = max(1.0, geometry_score) if same_caption else geometry_score
    if continuation_caption and not conflict and not same_caption:
        caption_score += 0.12
    return {
        "slot_id": right.id, "left_caption": left.caption, "right_caption": right.caption,
        "caption_conflict": conflict, "same_caption": same_caption,
        "horizontal_iou": round(column_position, 6), "header_overlap": round(header_overlap, 6),
        "page_edge_score": round(page_edges, 6), "geometry_score": round(geometry_score, 6),
        "caption_score": round(caption_score, 6),
    }


def ranked_target(options, score_key, use_caption):
    compatible = [item for item in options if not use_caption or not item["caption_conflict"]]
    winner = max(compatible, key=lambda item: item[score_key], default=None)
    return winner["slot_id"] if winner and winner[score_key] >= SCORE_MINIMUM else None


def predict_window(window, pdf, line_cache):
    left = visible_slot(window["anchor"], pdf, line_cache)
    right_parts = [window["candidate"]]
    if window.get("alternate_wrong_slot") is not None:
        right_parts.append(window["alternate_wrong_slot"])
    ordered = sorted((visible_slot(part, pdf, line_cache) for part in right_parts), key=lambda slot: slot.index)
    options = [features(left, slot) for slot in ordered]
    first = options[0]
    decisions = {
        "position": first["slot_id"],
        "caption_conflict": None if first["caption_conflict"] else first["slot_id"],
        "geometry_header": ranked_target(options, "geometry_score", False),
        "caption_geometry_header": ranked_target(options, "caption_score", True),
    }
    return decisions, options


def predict(cases):
    output = []
    for case in cases:
        path = Path(case["pdf"])
        if sha(path) != case["pdf_sha256"]:
            raise ValueError(f"Original PDF changed: {path}")
        with pymupdf.open(path) as pdf:
            cache = {}
            for window_kind in WINDOWS:
                started = perf_counter()
                decisions, options = predict_window(case[window_kind], pdf, cache)
                elapsed = perf_counter() - started
                for arm, target in decisions.items():
                    output.append({"id": case["id"], "split": case["split"], "window": window_kind, "arm": arm,
                                   "predicted_target_slot_id": target, "status": "ok",
                                   "cpu_window_seconds_shared": round(elapsed, 6), "options": options})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("development", "holdout"))
    parser.add_argument("--source-check", type=Path, help="Join a preflight development PDF receipt")
    args = parser.parse_args()
    cases = [case for case in read_cases(args.cases) if args.split is None or case["split"] == args.split]
    if args.source_check:
        source = {row["id"]: row for row in json.loads(args.source_check.read_text())["source_rows"]}
        cases = [case | {key: source[case["id"]][key] for key in ("pdf", "pdf_sha256")} for case in cases]
    if not cases:
        parser.error("No cases with the requested split")
    results = predict(cases)
    staged = args.output.with_suffix(args.output.suffix + ".tmp")
    staged.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in results))
    staged.replace(args.output)
    print(f"Saved {len(results)} CPU predictions for {len(cases)} PDFs")


if __name__ == "__main__":
    main()
