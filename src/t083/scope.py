"""Study question-dependent materialization of native PDF table rows."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re
from time import perf_counter
import unicodedata

from PIL import Image
import pymupdf
import torch
from transformers import AutoImageProcessor, AutoModelForObjectDetection

from src.t053.runtime import sha
from src.t081.count_anchor import below_caption
from src.t081.pair_rules import (CAPTION, PROSE_VERB, SCORE_MINIMUM, caption_for, features, page_lines,
                                 visible_header, Slot)
from src.t081.replay import TABLE_NUMBER
from src.t082.qualification_probe import native_cells, attached_line
from src.t082.table_detector_probe import boxes_for_case, WEIGHTS_SHA256

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT.parent / "artifacts/T083"
DETECT = Path("/tmp/mpdoc-t082-table-transformer")
STRUCTURE = ART / "table-transformer-structure-recognition"
DPI = 144
EDGE_GAP_PT = 1.8
THRESHOLD = .50
ARMS = ("materialize_then_slice", "scope_then_materialize")
ENDPOINT = re.compile(r'(?:through|up to and including) (?:the )?row (?:labeled|labelled|with (?:the )?label) "([^"]+)"', re.I)
LITERAL = re.compile(r'(?:complete entry is exactly|complete cell (?:value )?is exactly|entry exactly equal to) "([^"]+)"', re.I)
CONTINUED = re.compile(r"continued|continuation", re.I)


def read_records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def put_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        json.dump(record, output, ensure_ascii=False, indent=2)
        output.write("\n")


def visible(case):
    return {key: case[key] for key in ("id", "pdf", "pdf_sha256", "pages")} | {
        "questions": [{key: question[key] for key in ("qid", "question")} for question in case["questions"]]
    }


def key(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def label_key(text):
    return "".join(c for c in key(text) if c.isalnum())


def area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


@dataclass(frozen=True)
class Query:
    table: str
    endpoint: str | None
    literal: str | None

    @classmethod
    def read(cls, question):
        table = TABLE_NUMBER.search(question)
        endpoint = ENDPOINT.search(question)
        literal = LITERAL.search(question)
        if table is None:
            raise ValueError(f"No numbered table in {question!r}")
        return cls(table[1].casefold(), endpoint[1] if endpoint else None, literal[1] if literal else None)


def find_endpoint(rows, endpoint):
    target = label_key(endpoint)
    if not target:
        return None
    exact = [row["id"] for row in rows if any(label_key(cell["text"]) == target for cell in row["cells"])]
    if exact:
        return exact[0] if len(exact) == 1 else None
    target_words = re.findall(r"\w+", key(endpoint))
    if not target_words or len(target) < 2 or (len(target_words) == 1 and len(target) < 4 and not any(map(str.isdigit, target))):
        return None
    approximate = []
    for row in rows:
        for cell in row["cells"]:
            words = re.findall(r"\w+", key(cell["text"]))
            if words[:len(target_words)] == target_words:
                approximate.append(row["id"])
                break
    return approximate[0] if len(approximate) == 1 else None


def qualifies(row, query):
    return query.literal is None or any(key(cell["text"]) == key(query.literal) for cell in row["cells"])


def counter(rows, query):
    return [row for row in rows if qualifies(row, query)]


def collect_chain(by_page, lines, target):
    above = [(p, slot) for p, options in sorted(by_page.items()) for slot in options
             if slot.caption and slot.caption["number"] == target and not slot.caption["continued"]]
    if not above:
        above = [(p, slot) for p, options in sorted(by_page.items()) for slot in options
                 if slot.caption and slot.caption["number"] == target]
    if above:
        page, current = above[0]
        chain, trace = [current.id], []
        while options := by_page.get(page + 1):
            chosen = next((slot for slot in options if slot.caption and slot.caption["number"] == target), None)
            chosen = chosen or next((slot for slot in options if slot.caption is None), None)
            trace.append({"page": page + 1, "from": current.id, "chosen": chosen.id if chosen else None,
                          "options": [slot.id for slot in options]})
            if chosen is None:
                break
            current = chosen
            chain.append(chosen.id)
            page += 1
        return chain, "above", trace

    for page, options in sorted(by_page.items()):
        if len(options) != 1 or options[0].caption is not None:
            continue
        current = options[0]
        if below_caption(current, lines[page], target) is None:
            continue
        chain, trace = [current.id], []
        while options := by_page.get(page - 1):
            scores = [(slot, features(slot, current)) for slot in options
                      if (not slot.caption or slot.caption["number"] == target)
                      and not below_conflict(slot, lines[page - 1], target)]
            best = max(scores, key=lambda item: item[1]["caption_score"], default=None)
            chosen = best[0] if best and best[1]["caption_score"] >= SCORE_MINIMUM else None
            trace.append({"page": page - 1, "from": current.id, "chosen": chosen.id if chosen else None,
                          "scores": [item | {"preceding": slot.id} for slot, item in scores]})
            if chosen is None:
                break
            current = chosen
            chain.insert(0, chosen.id)
            page -= 1
        return chain, "below", trace
    return [], "no_anchor", []


def below_conflict(slot, lines, target):
    for line in lines:
        text = key(line.text)
        hit = CAPTION.match(text)
        if hit and hit[1] != target and not PROSE_VERB.match(text[hit.end(1):]):
            if below_caption(slot, [line], hit[1]) is not None:
                return True
    return False


def metadata(pdf, slots):
    traces, by_page, lines = {}, defaultdict(list), {}
    for raw in slots:
        page_number = raw["page"]
        page = pdf[page_number - 1]
        if page_number not in lines:
            lines[page_number] = page_lines(page)
        box = tuple(raw["bbox"])
        rotation = page.rotation
        if rotation in (90, 270):
            size = (page.rect.height, page.rect.width)
        else:
            size = (page.rect.width, page.rect.height)
        slot = Slot(raw["id"], raw["index"], box, size, visible_header(page, box), caption_for(box, lines[page_number]))
        by_page[page_number].append(slot)
        traces[slot.id] = {"caption": slot.caption, "header_tokens": sorted(slot.header)}
    return by_page, lines, traces


def load_model(path, weights_sha=None):
    if weights_sha and sha(path / "model.safetensors") != weights_sha:
        raise ValueError(f"Changed checkpoint: {path}")
    processor = AutoImageProcessor.from_pretrained(path, local_files_only=True)
    model = AutoModelForObjectDetection.from_pretrained(path, local_files_only=True, use_safetensors=True).eval()
    return processor, model


def intervals(boxes, axis):
    boxes = sorted(boxes, key=lambda box: center(box)[axis])
    if not boxes:
        return []
    dividers = [boxes[0][axis]]
    for left, right in zip(boxes, boxes[1:]):
        a, b = center(left)[axis], center(right)[axis]
        seam = (left[axis + 2] + right[axis]) / 2
        dividers.append(max(a, min(b, seam)))
    dividers.append(boxes[-1][axis + 2])
    return list(zip(dividers, dividers[1:]))


def assign(point, bands):
    return next((i for i, (start, stop) in enumerate(bands) if start <= point < stop), None)


def render_crop(page, bbox):
    rotation = page.rotation
    page.set_rotation(0)
    try:
        rect = pymupdf.Rect(bbox) & page.rect
        pix = page.get_pixmap(clip=rect, dpi=DPI, colorspace=pymupdf.csRGB, alpha=False)
    finally:
        page.set_rotation(rotation)
    image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    return image, (pix.x * 72 / DPI, pix.y * 72 / DPI)


def word_tokens(text):
    return re.findall(r"[^\W_]+", key(text))


def native_marker(words, endpoint):
    needle = word_tokens(endpoint)
    if not needle:
        return None
    seen = {}
    for order in (words, sorted(words, key=lambda word: (round(word[1] / 3), word[0]))):
        flat = [(token, word[:4]) for word in order for token in word_tokens(word[4])]
        for i in range(len(flat) - len(needle) + 1):
            if [token for token, _ in flat[i:i+len(needle)]] != needle:
                continue
            boxes = [box for _, box in flat[i:i+len(needle)]]
            rect = [min(box[0] for box in boxes), min(box[1] for box in boxes),
                    max(box[2] for box in boxes), max(box[3] for box in boxes)]
            if rect[3] - rect[1] <= 95:
                seen[tuple(rect)] = rect
    return next(iter(seen.values())) if len(seen) == 1 else None


def extract(page, slot, recognizer, endpoint=None, literal=None):
    started = perf_counter()
    if slot.get("classification") == "table rotated":
        return [], {"status": "unsupported_rotated_detection", "pixels": 0, "seconds": perf_counter() - started}
    image, (origin_x, origin_y) = render_crop(page, slot["bbox"])
    processor, model = recognizer
    batch = processor(images=image, return_tensors="pt")
    parsed = processor.post_process_object_detection(model(**batch), threshold=THRESHOLD,
                                                    target_sizes=[(image.height, image.width)])[0]
    parts = defaultdict(list)
    structure = []
    for label, confidence, crop in zip(parsed["labels"], parsed["scores"], parsed["boxes"], strict=True):
        x0, y0, x1, y1 = (v * 72 / DPI for v in crop.tolist())
        box = (origin_x + x0, origin_y + y0, origin_x + x1, origin_y + y1)
        name = model.config.id2label[label.item()]
        structure.append({"label": name, "bbox": box, "score": round(confidence.item(), 6)})
        if area(box):
            parts[name].append(box)
    rows = intervals(parts["table row"], 1)
    cols = intervals(parts["table column"], 0)
    native = [word for word in page.get_text("words", clip=pymupdf.Rect(slot["bbox"]))
              if slot["bbox"][0] <= center(word)[0] <= slot["bbox"][2]]
    if rows and native:
        # Structure boxes can end inside the bottom printed row. A bounded extension
        # retains text aligned to that last row without absorbing a separate row.
        y0, y1 = rows[-1]
        limit = min(slot["bbox"][3], y1 + min(6.0, .3 * (y1 - y0)))
        # Preserve the observed structure when the detector crop ends earlier.
        rows[-1] = (y0, max(y1, limit))
    contents, edge_contents = defaultdict(list), defaultdict(list)
    spanning = []
    for box in parts["table spanning cell"]:
        ri = [i for i, (y0, y1) in enumerate(rows) if box[1] <= (y0+y1)/2 <= box[3]]
        ci = [i for i, (x0, x1) in enumerate(cols) if box[0] <= (x0+x1)/2 <= box[2]]
        if ri and ci:
            spanning.append((box, ri, ci))
    merged = defaultdict(list)
    for word in native:
        x, y = center(word)
        i, j = assign(y, rows), assign(x, cols)
        if i is None:
            continue
        if j is None:
            if cols:
                edge_contents[i, -1 if x < cols[0][0] else len(cols)].append(word)
            continue
        span = next((k for k, (box, ri, ci) in enumerate(spanning)
                     if i in ri and j in ci and box[0] <= x <= box[2] and box[1] <= y <= box[3]), None)
        if span is None:
            contents[i, j].append(word)
        else:
            merged[span].append(word)

    def tokens(selected):
        # MuPDF's visual sort preserves the distinction between native lines in a wrapped cell.
        ordered = sorted(selected, key=lambda word: (round(center(word)[1] / 2), word[0]))
        return " ".join(word[4] for word in ordered)

    result = []
    for i, (y0, y1) in enumerate(rows):
        y = (y0 + y1) / 2
        if any(box[1] <= y <= box[3] for box in parts["table column header"]):
            continue
        cells = [{"column": j, "text": tokens(contents[i, j]),
                  "bbox": [x0, y0, x1, y1]}
                 for j, (x0, x1) in enumerate(cols) if contents[i, j]]
        for k, (box, ri, ci) in enumerate(spanning):
            if i in ri and merged[k]:
                cells.append({"column": ci[0], "text": tokens(merged[k]), "bbox": box})
        for edge in (-1, len(cols)):
            words = edge_contents[i, edge]
            if not words:
                continue
            # Recover an entire outer cell only if separated by visible whitespace.
            # Otherwise repair the clipped edge cell's text.
            j = 0 if edge == -1 else len(cols) - 1
            neighboring = contents[i, j]
            closest_gap = (min(w[0] for w in neighboring) - max(w[2] for w in words)
                           if neighboring and edge == -1 else
                           min(w[0] for w in words) - max(w[2] for w in neighboring)
                           if neighboring else float("inf"))
            adjacent = next((cell for cell in cells if cell["column"] == j), None)
            if adjacent and closest_gap < EDGE_GAP_PT:
                adjacent["text"] = tokens(neighboring + words)
            else:
                cells.append({"column": edge, "text": tokens(words),
                              "bbox": [min(w[0] for w in words), y0, max(w[2] for w in words), y1]})
        if literal and cells and not any(key(cell["text"]) == key(literal) for cell in cells):
            band = [word for word in native if y0 <= center(word)[1] < y1]
            native_segments = native_cells(band)
            for value, bbox in native_segments:
                if value == key(literal) and not any(attached_line(bbox, other) for _, other in native_segments if other is not bbox):
                    cells.append({"column": len(cols)+1, "text": value, "bbox": bbox, "source": "native_word_band"})
        if cells:
            cells.sort(key=lambda cell: cell["column"])
            result.append({"id": f"{slot['id']}R{i+1:03d}", "page": slot["page"], "slot": slot["id"],
                           "bbox": [slot["bbox"][0], y0, slot["bbox"][2], y1], "cells": cells})
    return result, {"status": "ok" if rows and cols else "no_structure", "pixels": image.width * image.height,
                    "seconds": perf_counter() - started, "structure": structure, "native_words": len(native),
                    "native_endpoint": native_marker(native, endpoint) if endpoint else None}


def scope_records(query, chain, reader, arm):
    loaded, used = [], []
    body = []
    endpoint = None
    state = "no_anchor" if not chain else ("endpoint_not_found" if query.endpoint else "ok")
    for slot_id in chain:
        records, cost = reader(slot_id)
        loaded.append({"slot": slot_id, **cost})
        if endpoint is None:
            used.append(slot_id)
            cutoff = None
            if query.endpoint:
                marker = cost.get("native_endpoint")
                if marker:
                    y = center(marker)[1]
                    aligned = next((row["id"] for row in records if row["bbox"][1] <= y < row["bbox"][3]), None)
                    endpoint = aligned or f"native:{slot_id}"
                    if aligned is None:
                        cutoff = marker[3]
                else:
                    endpoint = find_endpoint(records, query.endpoint)
            for item in records:
                if cutoff is not None and center(item["bbox"])[1] > cutoff:
                    break
                body.append(item)
                if item["id"] == endpoint:
                    break
            if endpoint:
                state = "ok"
        if endpoint and arm == ARMS[1]:
            break
    picked = counter(body, query) if state == "ok" else []
    return {"arm": arm, "status": state, "answer": len(picked) if state == "ok" else None,
            "read_slots": loaded, "used_slots": used if state == "ok" else [],
            "included_rows": picked, "scoped_rows": body if state == "ok" else [],
            "endpoint": endpoint, "selected_chain": chain}


def run_case(case, detector, recognizer, archive=None):
    if sha(Path(case["pdf"])) != case["pdf_sha256"]:
        raise ValueError(f"PDF hash mismatch: {case['id']}")
    if archive is None:
        detections, page_cost = boxes_for_case(case, *detector)
    else:
        detections = archive["detections"]
        page_cost = archive.get("detection_diagnostics", archive.get("detector_pages"))
    by_id = {slot["id"]: slot for slot in detections}
    results = []
    with pymupdf.open(case["pdf"]) as pdf:
        page_cost = [row | {"pixels": (pdf[row["page"] - 1].rect * pymupdf.Matrix(100/72, 100/72)).irect.get_area()}
                     for row in page_cost]
        started = perf_counter()
        by_page, lines, cues = metadata(pdf, detections)
        metadata_seconds = perf_counter() - started
        chains = {}

        for item in case["questions"]:
            query = Query.read(item["question"])
            if query.table not in chains:
                chains[query.table] = collect_chain(by_page, lines, query.table)
            chain, anchor, trace = chains[query.table]
            def reader(slot_id):
                slot = by_id[slot_id]
                return extract(pdf[slot["page"] - 1], slot, recognizer, query.endpoint, query.literal)
            for arm in ARMS:
                record = scope_records(query, chain, reader, arm)
                results.append(record | {"qid": item["qid"], "anchor": anchor, "links": trace})
    return {"id": case["id"], "detections": detections, "detector_pages": page_cost,
            "metadata_seconds": metadata_seconds, "cues": cues,
            "predictions": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--detections", type=Path, nargs="+")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cases = [visible(case) for case in read_records(args.inputs)]
    archive = ({case["id"]: case for path in args.detections for case in read_records(path)}
               if args.detections else None)
    detector = load_model(DETECT, WEIGHTS_SHA256) if archive is None else None
    recognizer = load_model(STRUCTURE)
    with torch.inference_mode(), args.output.open("x", encoding="utf-8") as output:
        for i, case in enumerate(cases, 1):
            output.write(json.dumps(run_case(case, detector, recognizer, archive and archive[case["id"]]),
                                    ensure_ascii=False) + "\n")
            output.flush()
            print(f"{i}/{len(cases)} {case['id']}", flush=True)


if __name__ == "__main__":
    main()
