"""Build shared automatic row, header and probe geometry from PDF + question only."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter
import unicodedata

from PIL import Image
import pymupdf
import torch

from src.t081.count_anchor import below_caption
from src.t081.pair_rules import CAPTION, PROSE_VERB, Slot, caption_for, normalize, page_lines
from src.t082.qualification_probe import center, native_cells
from src.t082.table_detector_probe import REVISION, WEIGHTS_SHA256, boxes_for_case
from src.t083.scope import DETECT, STRUCTURE, load_model

OUT = Path("research/results/T087")
HEADER_DPI = 60
MAX_PAGES = 9
MAX_PROBES = 5
PROBE_WIDTH_FRACTION = .58
NUMBER = re.compile(r"([+\-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)([%*†‡]*)")
ALNUM = re.compile(r"[^\W_]+", re.UNICODE)


def sha(path):
    signature = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            signature.update(chunk)
    return signature.hexdigest()


def load_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def append(stream, record):
    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    stream.flush()


def key(text):
    return "".join(ALNUM.findall(unicodedata.normalize("NFKC", str(text)).casefold()))


def literal(text):
    match = NUMBER.fullmatch(normalize(text).replace(" ", ""))
    if match is None:
        return None
    value = Decimal(match[1].replace(",", "").replace("−", "-"))
    return [str(value.normalize()), "%" in match[2]]


def row_groups(words, prefix):
    observations = []
    for word in sorted(words, key=lambda w: (center(w)[1], w[0])):
        line = observations[-1] if observations else []
        if line and abs(center(word)[1] - center(line[0])[1]) <= .45 * min(word[3] - word[1], line[0][3] - line[0][1]):
            line.append(word)
        else:
            observations.append([word])
    output = []
    for idx, band in enumerate(observations):
        cells = [{"id": f"{prefix}{idx + 1:02d}-{j + 1:02d}", "text": text, "value": literal(text), "box": box}
                 for j, (text, box) in enumerate(native_cells(band))]
        output.append({"bbox": [min(w[0] for w in band), min(w[1] for w in band),
                                max(w[2] for w in band), max(w[3] for w in band)],
                       "word_count": len(band), "cells": cells})
    return output


def read_header(document, probe):
    """Read only the selected candidate rectangle. No initial or sibling reading here."""
    started = perf_counter()
    page = document[probe["page"] - 1]
    band = pymupdf.Rect(probe["bbox"])
    excluded = probe.get("exclude_bbox")
    if excluded and band.y0 < excluded[1] < band.y1:
        band.y1 = excluded[1]
    if band.is_empty or (excluded and band.y0 >= excluded[1]):
        words = []
    else:
        words = page.get_text("words", clip=band)
    groups = row_groups(words, probe["id"] + "-")
    role_keys = probe.get("role_keys", ())
    rows = []
    for group in groups:
        cells = group["cells"]
        contains_role = any(key(cell["text"]) in role_keys for cell in cells)
        if sum(cell["value"] is not None for cell in cells) >= 2 and not contains_role:
            continue
        rows.append(group)
    return probe | {"rows": rows, "words": len(words), "included_words": sum(r["word_count"] for r in rows),
                    "seconds": perf_counter() - started, "read_bbox": list(band)}


def label_rows(case, lines):
    needle = key(case["row_label"])
    hits = {}
    for page, source in lines.items():
        for line in source:
            text = key(line.text)
            if text == needle or (len(needle) >= 8 and text.startswith(needle)):
                rect = list(line.box)
                hits[page, tuple(round(v, 1) for v in rect)] = (page, rect, "line_exact" if text == needle else "line_prefix")
    return list(hits.values())


def captions(lines, number):
    result = []
    for page, source in lines.items():
        for line in source:
            normalized = normalize(line.text)
            match = CAPTION.match(normalized)
            if match and match[1].casefold() == number and not PROSE_VERB.match(normalized[match.end(1):]):
                result.append((page, line))
    return result


def visible_pages(hit_pages, caption_pages, n_pages):
    priority = {}
    for i in hit_pages:
        for distance in range(4):
            for j in {i - distance, i + distance}:
                if 1 <= j <= n_pages:
                    priority[j] = min(priority.get(j, 99), 2 * distance)
    for page in caption_pages:
        priority[page] = min(priority.get(page, 99), 1)
    return sorted(sorted(priority, key=lambda n: (priority[n], n))[:MAX_PAGES])


def contains_center(bbox, reference):
    x, y = center(reference)
    return bbox[0] <= x <= bbox[2] and bbox[1] <= y <= bbox[3]


def normalized_alignment(first, target):
    return max(0, min(first[2], target[2]) - max(first[0], target[0])) / max(
        1.0, max(first[2], target[2]) - min(first[0], target[0])
    )


def table_id(hypothesis, page, lines, number):
    box = hypothesis["bbox"]
    title = caption_for(box, lines)
    if title:
        return title["number"], "above_caption"
    slot = Slot(hypothesis["id"], hypothesis["index"], tuple(box), (page.rect.width, page.rect.height),
                frozenset(), None)
    if below_caption(slot, lines, number):
        return number, "below_caption"
    return None, None


def anchor_candidates(document, row_hits, boxes, needle):
    shortlisted, count_words = [], 0
    for slot in boxes:
        page = document[slot["page"] - 1]
        active = [hit for hit in row_hits if hit[0] == slot["page"] and contains_center(slot["bbox"], hit[1])]
        if not active:
            continue
        clip = pymupdf.Rect(slot["bbox"])
        for _, hit, _ in active:
            band = clip & pymupdf.Rect(clip.x0, hit[1] - 8, clip.x1, hit[3] + 8)
            words = page.get_text("words", clip=band)
            count_words += len(words)
            for row in row_groups(words, "R"):
                cells = row["cells"]
                labels = [key(cell["text"]) for cell in cells]
                exact = needle in labels
                prefix = any(len(needle) >= 8 and label.startswith(needle) for label in labels)
                if not exact and not prefix and not abs(center(row["bbox"])[1] - center(hit)[1]) <= 4:
                    continue
                numeric = sum(cell["value"] is not None for cell in cells)
                if numeric < 2:
                    continue
                score = (slot["table_match"], exact, prefix, -abs(center(row["bbox"])[1] - center(hit)[1]),
                         slot["score"], -slot["page"])
                shortlisted.append((score, slot, row | {"page": slot["page"], "label_box": hit,
                                                       "cells": [cell | {"id": f"C{i + 1:02d}"} for i, cell in enumerate(cells)]}))
    return max(shortlisted, key=lambda hit: hit[0], default=None), count_words


def header_geometry(page, slot, structure):
    """Estimate a header band from a geometry-only 60 dpi rendering."""
    frame = pymupdf.Rect(slot["bbox"])
    pix = page.get_pixmap(clip=frame, dpi=HEADER_DPI, colorspace=pymupdf.csRGB, alpha=False)
    image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    processor, model = structure
    model_input = processor(images=image, return_tensors="pt")
    predictions = processor.post_process_object_detection(
        model(**model_input), threshold=.50, target_sizes=[(image.height, image.width)]
    )[0]
    scale = 72 / HEADER_DPI
    header = []
    for label, coords, confidence in zip(predictions["labels"], predictions["boxes"], predictions["scores"], strict=True):
        if model.config.id2label[label.item()] != "table column header":
            continue
        box = pymupdf.Rect((pix.x + coords[0].item()) * scale, (pix.y + coords[1].item()) * scale,
                           (pix.x + coords[2].item()) * scale, (pix.y + coords[3].item()) * scale) & frame
        if not box.is_empty and box.y0 <= frame.y0 + 24:
            header.append((box, confidence.item()))
    if header:
        chosen, confidence = max(header, key=lambda rec: rec[1])
        crop = [frame.x0, max(frame.y0, chosen.y0 - 2), frame.x1, min(frame.y1, chosen.y1 + 2, chosen.y0 + 54)]
        return crop, "detected_header", confidence, pix.width * pix.height
    return [frame.x0, frame.y0, frame.x1, min(frame.y1, frame.y0 + 25)], "short_top_fallback", 0., pix.width * pix.height


def plan_probe(page, slot, target, row, roles, structure):
    bbox, basis, confidence, pixels = header_geometry(page, slot, structure)
    delta = slot["page"] - target["page"]
    stage = "earlier_header" if delta < 0 else "later_header" if delta > 0 else (
        "local_header" if slot["id"] == target["id"] else "same_page_other")
    exclude = row["bbox"] if stage == "local_header" else None
    if slot["page"] == row["page"] and bbox[1] < row["bbox"][3] and bbox[3] > row["bbox"][1]:
        exclude = row["bbox"]
        bbox[3] = max(bbox[1], min(bbox[3], exclude[1] - .25))
    return {"id": slot["id"], "page": slot["page"], "bbox": bbox, "part_bbox": slot["bbox"],
            "part_id": slot["id"], "kind": stage, "table_match": slot["table_match"],
            "caption_number": slot["caption_number"], "relation_basis": slot["relation_basis"],
            "column_alignment": normalized_alignment(slot["bbox"], target["bbox"]),
            "geometry_basis": basis, "geometry_confidence": round(confidence, 5),
            "preview_pixels": pixels, "exclude_bbox": exclude, "role_keys": [key(role) for role in roles]}


def earlier_rank(slot, target):
    return (slot["caption_number"] is not None and not slot["table_match"],
            -int(slot["table_match"]), abs(slot["page"] - target["page"]),
            -normalized_alignment(slot["bbox"], target["bbox"]), slot["page"], slot["id"])


def header_tiles(probe):
    left, top, right, bottom = probe["bbox"]
    width = (right - left) * PROBE_WIDTH_FRACTION
    return [probe | {"id": probe["id"] + side, "bbox": [start, top, end, bottom], "tile": side}
            for side, start, end in (("L", left, left + width), ("R", right - width, right))]


def build(case, detector, structure):
    started = perf_counter()
    if sha(case["pdf"]) != case["pdf_sha256"]:
        raise ValueError(f"Changed source PDF {case['id']}")
    number = case["table"].split()[-1].casefold()
    evidence = case | {"row": None, "target_part": None, "probes": [], "header_probes": [], "local": None}
    with pymupdf.open(case["pdf"]) as document:
        lines = {p.number + 1: page_lines(p) for p in document if not p.rotation}
        hit = label_rows(case, lines)
        if not hit:
            for p in document:
                if not p.rotation:
                    hit.extend((p.number + 1, list(rect), "native_search") for rect in p.search_for(case["row_label"]))
        named = captions(lines, number)
        evidence["common"] = {"indexed_pages": len(lines), "indexed_native_lines": sum(map(len, lines.values())),
                              "row_mentions": hit, "caption_pages": sorted({p for p, _ in named}),
                              "detected_slots": [], "detector_pages": [],
                              "row_words": 0, "header_preview_pixels": 0}
        if not hit:
            return evidence | {"status": "row_label_not_located", "seconds": perf_counter() - started}
        pages = visible_pages({p for p, *_ in hit}, {p for p, _ in named}, len(document))
        slots, costs = boxes_for_case({"pdf": case["pdf"], "pages": pages}, *detector)
        for slot in slots:
            page = document[slot["page"] - 1]
            seen_number, basis = table_id(slot, page, lines.get(slot["page"], ()), number)
            slot.update(caption_number=seen_number, table_match=seen_number == number, relation_basis=basis)
        supported = [s for s in slots if s["classification"] == "table" and s["page"] in lines]
        choice, counts = anchor_candidates(document, hit, supported, key(case["row_label"]))
        evidence["common"].update(detected_slots=slots, detector_pages=costs, row_words=counts)
        if choice is None:
            return evidence | {"status": "numeric_row_not_in_detected_table", "seconds": perf_counter() - started}
        _, target, row = choice
        probes = [s for s in supported if s["id"] != target["id"] and (
            s["table_match"] or abs(s["page"] - target["page"]) <= 3
        ) and (s["caption_number"] is None or s["table_match"])]
        probes.sort(key=lambda s: earlier_rank(s, target))
        candidates = [plan_probe(document[s["page"] - 1], s, target, row, case["roles"], structure)
                      for s in [target, *probes[:MAX_PROBES]]]
        evidence["common"]["header_preview_pixels"] = sum(probe["preview_pixels"] for probe in candidates)
        return evidence | {"row": row, "target_part": target, "header_probes": candidates[1:],
                           "probes": [tile for probe in candidates[1:] for tile in header_tiles(probe)],
                           "local": read_header(document, candidates[0]), "status": "ready",
                           "seconds": perf_counter() - started}


def paid_views(record):
    with pymupdf.open(record["pdf"]) as document:
        rows = [record["local"]] if record["local"] else []
        rows += [read_header(document, probe) for probe in record["header_probes"]]
    return {"id": record["id"], "views": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    cases = load_rows(args.input)[:args.limit] if args.limit else load_rows(args.input)
    if not cases or len({case["pdf_sha256"] for case in cases}) != len(cases):
        raise ValueError("Expected nonempty distinct PDF files")
    if any(set(case) != {"id", "pdf", "pdf_sha256", "table", "row_label", "roles"} for case in cases):
        raise ValueError("Expected public question-only projection")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    started = perf_counter()
    detector = load_model(DETECT, WEIGHTS_SHA256)
    structure = load_model(STRUCTURE)
    paths = args.out / "evidence.jsonl", args.out / "header_views.jsonl"
    totals = Counter()
    with torch.inference_mode(), paths[0].open("x", encoding="utf-8") as trip, paths[1].open("x", encoding="utf-8") as views:
        for case in cases:
            record = build(case, detector, structure)
            paid = paid_views(record)
            append(trip, record)
            append(views, paid)
            totals[record["status"]] += 1
            totals["indexed_pages"] += record["common"]["indexed_pages"]
            totals["detector_pages"] += len(record["common"]["detector_pages"])
            totals["header_preview_pixels"] += record["common"]["header_preview_pixels"]
            totals["all_header_words"] += sum(v["words"] for v in paid["views"])
            totals["all_header_regions"] += len(paid["views"])
            print(case["id"], record["status"], len(record["probes"]), [v["words"] for v in paid["views"]], flush=True)
    write_json(args.out / "extractor_execution.json", {"seconds": perf_counter() - started,
               "input_sha256": sha(args.input), "source_sha256": sha(__file__), "assets": {
                   "detector_revision": REVISION, "detector_weights_sha256": WEIGHTS_SHA256,
                   "structure_weights_sha256": sha(STRUCTURE / "model.safetensors")},
               "hashes": {str(path): sha(path) for path in paths}, "counts": totals})


if __name__ == "__main__":
    main()
