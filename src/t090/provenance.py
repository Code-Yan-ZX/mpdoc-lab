"""Compare header provenance attribution with fixed numeric cells and header observations."""

import argparse
from collections import Counter
from itertools import product
import json
from math import fsum
from pathlib import Path
from time import perf_counter

import pymupdf

from src.t081.pair_rules import CAPTION, CONTINUED, normalize, page_lines
from src.t087 import binding
from src.t088 import reader


ARMS = ("geometry", "earliest", "nearest_upstream", "upstream",
        "caption_nearest", "caption_barrier", "caption_chain", "caption_other_number", "caption_repeated_chain")
MAX_INTERMEDIATE_PAGES = 4
MIN_HORIZONTAL_OVERLAP = .55
MIN_CAPTION_OVERLAP = .45
CAPTION_PROXIMITY = 54


def _page_order(page, box):
    y = max(0., _mid_y(box))
    return page + y / (1000 + y)


def _mid_y(box):
    return (box[1] + box[3]) / 2


def _pos(page, box):
    return page, _mid_y(box)


def _intersection_x(a, b):
    return max(0., min(a[2], b[2]) - max(a[0], b[0]))


def _align_x(a, b):
    union = max(a[2], b[2]) - min(a[0], b[0])
    return _intersection_x(a, b) / union if union > 0 else 0.


def _caption_hits(caption, frame):
    return _intersection_x(caption["box"], frame) >= MIN_CAPTION_OVERLAP * (caption["box"][2] - caption["box"][0])


def _metadata(document, pages):
    started = perf_counter()
    anchors, words, text_lines = [], 0, 0
    for page in sorted(pages):
        lines = page_lines(document[page - 1])
        words += sum(len(line.text.split()) for line in lines)
        text_lines += len(lines)
        for line in lines:
            match = CAPTION.match(normalize(line.text))
            if not match:
                continue
            number, suffix = match.groups()
            title = normalize(line.text)
            tail = title[match.start(2) - 1:]
            continues = bool(CONTINUED.match(suffix))
            if not (tail.lstrip().startswith((":", ".")) or suffix.lstrip().startswith((":", ".")) or continues):
                continue
            anchors.append({"page": page, "box": list(line.box), "number": number.casefold(),
                            "continued": continues, "text": title})
    return anchors, {"native_pages": len(pages), "native_words": words,
                     "native_lines": text_lines, "metadata_seconds": perf_counter() - started}


def _edge_box_pages(groups, target_page):
    pages = {target_page}
    for edges in groups:
        for edge in edges:
            earlier = min(edge["header_page"], target_page)
            later = max(edge["header_page"], target_page)
            pages.update((earlier, later))
            if later - earlier <= MAX_INTERMEDIATE_PAGES:
                pages.update(range(earlier + 1, later))
    return pages


def _attached_caption(captions, frame, page):
    candidates = []
    for caption in captions:
        if caption["page"] != page or not _caption_hits(caption, frame):
            continue
        box = caption["box"]
        above = frame[1] - box[3]
        below = box[1] - frame[3]
        separation = max(above, below)
        if -8 <= separation <= CAPTION_PROXIMITY:
            candidates.append((abs(separation), caption))
    candidates.sort(key=lambda entry: (entry[0], entry[1]["box"], entry[1]["number"]))
    if not candidates or any(other["number"] != candidates[0][1]["number"] and score <= candidates[0][0] + 8
                             for score, other in candidates[1:]):
        return None
    return candidates[0][1]


def _between(edge, row, captions, source_frame, target_frame):
    a = _pos(edge["header_page"], edge["header_box"])
    b = _pos(row["page"], row["bbox"])
    left, right = sorted((a, b))
    return [caption for caption in captions
            if left < _pos(caption["page"], caption["box"]) < right
            and _caption_hits(caption, source_frame) and _caption_hits(caption, target_frame)]


def _caption_of(view, captions, frame):
    known = view.get("caption_number")
    if known is not None:
        return str(known).casefold()
    attached = _attached_caption(captions, frame, view["page"])
    return attached["number"] if attached else None


def _allows_reprint(caption, edge, captions, source_frame, target_frame, source_number, target_number):
    if source_number == target_number == caption["number"]:
        return True
    return any(observed["number"] == caption["number"] and observed["text"] == caption["text"]
               and _pos(observed["page"], observed["box"]) <= _pos(edge["header_page"], edge["header_box"])
               and _caption_hits(observed, source_frame) and _caption_hits(observed, target_frame)
               for observed in captions)


def _connected(slots, source, row, target, number):
    first = source["page"]
    last = row["page"]
    if first == last:
        upper, lower = source["bbox"], target["bbox"]
        return (min(upper[3], lower[3]) >= max(upper[1], lower[1])
                and _align_x(upper, lower) >= MIN_HORIZONTAL_OVERLAP)
    if first > last or last - first > MAX_INTERMEDIATE_PAGES:
        return False
    current = [source["bbox"]]
    for page in range(first + 1, last):
        following = [s["bbox"] for s in slots if s["page"] == page
                     and s.get("caption_number") in (None, number)
                     and any(_align_x(s["bbox"], old) >= MIN_HORIZONTAL_OVERLAP for old in current)]
        if not following:
            return False
        current = following
    return any(_align_x(old, target["bbox"]) >= MIN_HORIZONTAL_OVERLAP for old in current)


def _select(groups, roles, priority=None):
    """The frozen distinct-cell decoder with optional provenance priority."""
    def edge_key(edge):
        prefix = priority(edge) if priority else ()
        return (*prefix, -edge["score"], edge["header_page"], edge["header_box"], edge["candidate_id"])

    best = [{edge["candidate_id"]: edge for edge in reversed(sorted(edges, key=edge_key))}
            for edges in groups]
    role_order = sorted(range(len(roles)), key=lambda i: roles[i])

    def pair_key(pair):
        present = [edge for edge in pair if edge]
        ranked = [priority(edge)[0] for edge in present] if priority else []
        return (-len(present), fsum(ranked), -fsum(edge["score"] for edge in present),
                tuple(pair[i]["candidate_id"] if pair[i] else "" for i in role_order))

    possibilities = product(*(list(entries.values()) + [None] for entries in best))
    chosen = min((pair for pair in possibilities if not all(pair)
                  or pair[0]["candidate_id"] != pair[1]["candidate_id"]), key=pair_key)
    return {"candidate_ids": [edge["candidate_id"] if edge else None for edge in chosen], "edges": list(chosen)}


def _subset(groups, predicate):
    return [[edge for edge in group if predicate(edge)] for group in groups]


def variants(case, views, document, *, audit=None):
    """Run source-attribution controls without changing any observed cells or titles."""
    roles = case["roles"]
    groups = binding.links(case, header_views=views)
    row = case.get("row")
    target = case.get("target_part")
    original = _select(groups, roles)
    result = dict.fromkeys(ARMS, original)
    if not row or not target or not any(groups):
        if audit is not None:
            audit.update({"native_pages": 0, "native_words": 0, "native_lines": 0, "metadata_seconds": 0.,
                          "role_edge_counts": [len(group) for group in groups], "candidate_views": {}})
        return result

    target_point = _pos(row["page"], row["bbox"])
    upstream = _subset(groups, lambda edge: _pos(edge["header_page"], edge["header_box"]) < target_point)
    result["earliest"] = _select(groups, roles, lambda edge: (_page_order(edge["header_page"], edge["header_box"]),))
    result["upstream"] = _select(upstream, roles)
    result["nearest_upstream"] = _select(upstream, roles, lambda edge: (
        _page_order(row["page"], row["bbox"]) - _page_order(edge["header_page"], edge["header_box"]),))

    captions, cost = _metadata(document, _edge_box_pages(groups, row["page"]))
    number = case["table"].split()[-1].casefold()
    by_id = {view["id"]: view for view in views}
    slots = [slot for slot in case.get("common", {}).get("detected_slots", [])
             if slot.get("classification") in ("table", "table rotated")]
    target_number = _caption_of(target, captions, target["bbox"])
    ledger = {}
    for group in upstream:
        for edge in group:
            uid = (edge["header_id"], edge["header_cell_id"])
            if uid in ledger:
                continue
            view = by_id[edge["header_id"]]
            frame = view.get("part_bbox") or target["bbox"]
            candidate = {"page": view["page"], "bbox": frame}
            explicit = _caption_of(view, captions, frame)
            intervening = _between(edge, row, captions, frame, target["bbox"])
            barriers = [caption for caption in intervening if caption["number"] != number or not caption["continued"]]
            connected = _connected(slots, candidate, row, target, number)
            unresolved = [caption for caption in barriers if caption["number"] != number or not (
                connected and _allows_reprint(caption, edge, captions, frame, target["bbox"], explicit, target_number))]
            ledger[uid] = {
                "number": explicit, "mismatch": explicit is not None and explicit != number,
                "barriers": barriers,
                "barriers_after_reprint_check": unresolved,
                "connected": connected,
            }

    def meta(edge):
        return ledger[edge["header_id"], edge["header_cell_id"]]

    visible_scope = _subset(upstream, lambda edge: not meta(edge)["mismatch"])
    reachable = _subset(visible_scope, lambda edge: not meta(edge)["barriers"])
    result["caption_nearest"] = _select(visible_scope, roles, lambda edge: (
        -int(meta(edge)["number"] == number),))
    result["caption_barrier"] = _select(reachable, roles)
    result["caption_chain"] = _select(reachable, roles, lambda edge: (
        -int(meta(edge)["number"] == number or meta(edge)["connected"]),))
    result["caption_other_number"] = _select(_subset(visible_scope, lambda edge: all(
        barrier["number"] == number for barrier in meta(edge)["barriers"])), roles)
    result["caption_repeated_chain"] = _select(_subset(visible_scope, lambda edge: not meta(edge)["barriers_after_reprint_check"]),
                                            roles, lambda edge: (
        -int(meta(edge)["number"] == number or meta(edge)["connected"]),))
    if audit is not None:
        audit.update(cost | {"captions": captions,
                     "role_edge_counts": [len(group) for group in groups],
                     "upstream_role_edge_counts": [len(group) for group in upstream],
                     "candidate_views": {f"{key[0]}/{key[1]}": entry for key, entry in ledger.items()}})
    return result


def predict(observations, prefix):
    started = perf_counter()
    records = binding.keyed(binding.read_rows(observations))
    predictions = []
    for identifier, record in records.items():
        case = record["case"]
        views = record["views"]
        audit = {}
        with pymupdf.open(case["pdf"]) as document:
            outcomes = variants(case, views, document, audit=audit)
        current = binding.select(case, header_views=views)
        if outcomes["geometry"] != current:
            raise ValueError(f"Frozen geometry decoder differs: {identifier}")
        predictions.append({"id": identifier, "case": {key: case.get(key) for key in ("id", "row", "target_part")},
                            "arms": {"frozen": record["baseline"]} | outcomes, "audit": audit})
    prediction_path = prefix.with_suffix(".predictions.jsonl")
    binding.write_rows(prediction_path, predictions)
    files = (observations, Path(__file__), Path(binding.__file__), prediction_path,
             prefix.parent / "provenance_protocol.md")
    freeze = {"files": {str(path): binding.digest(path) for path in files}, "cases": len(predictions),
              "observed_seconds": perf_counter() - started, "reference_opened": False}
    binding.write_json(prefix.with_suffix(".freeze.json"), freeze)


def score(references, prefix):
    freeze = json.loads(prefix.with_suffix(".freeze.json").read_bytes())
    source_archive = prefix.parent / "provenance_initial_source.py"
    for path, digest in freeze["files"].items():
        source = Path(path)
        if binding.digest(source) == digest:
            continue
        if source == Path(__file__) and source_archive.is_file() and binding.digest(source_archive) == digest:
            continue
        raise ValueError(f"Frozen provenance evidence or code changed: {source}")
    labels = binding.keyed([item for path in references for item in binding.read_rows(path)])
    predictions = binding.read_rows(prefix.with_suffix(".predictions.jsonl"))
    if not {record["id"] for record in predictions} <= labels.keys():
        raise ValueError("Missing provenance reference IDs")
    scored = []
    for entry in predictions:
        reference = labels[entry["id"]]
        metrics = {name: reader._strict_result(result, entry["case"], reference)
                   for name, result in entry["arms"].items()}
        scored.append({"id": entry["id"], "stratum": reference["stratum"], "metrics": metrics,
                       "audit": {key: entry["audit"][key] for key in ("native_pages", "native_words", "native_lines", "metadata_seconds")}})
    arms = tuple(predictions[0]["arms"])
    summary = {}
    for group, items in (("all", scored), *((s, [entry for entry in scored if entry["stratum"] == s])
                                             for s in sorted({entry["stratum"] for entry in scored}))):
        totals = {}
        for arm in arms:
            totals[arm] = dict(Counter({"strict_pairs": 0, "correct_headings": 0, "value_source_pairs": 0,
                                        "wins_vs_frozen": 0, "losses_vs_frozen": 0}))
            for item in items:
                current = item["metrics"][arm]
                baseline = item["metrics"]["frozen"]["strict_pair"]
                pair = current["strict_pair"]
                totals[arm]["strict_pairs"] += int(pair)
                totals[arm]["correct_headings"] += sum(current["heading_source_hits"])
                totals[arm]["value_source_pairs"] += int(all(current["value_source_hits"]))
                totals[arm]["wins_vs_frozen"] += int(pair and not baseline)
                totals[arm]["losses_vs_frozen"] += int(baseline and not pair)
        summary[group] = {"docs": len(items), "arms": totals}
    result = {"results": summary, "additional_caption_metadata_cost": {
        key: sum(entry["audit"][key] for entry in scored)
        for key in ("native_pages", "native_words", "native_lines", "metadata_seconds")},
        "references_sha256": {str(path): binding.digest(path) for path in references}}
    binding.write_rows(prefix.with_suffix(".scores.jsonl"), scored)
    binding.write_json(prefix.with_suffix(".summary.json"), result)
    print(json.dumps(result, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="phase", required=True)
    predict_parser = subparsers.add_parser("predict")
    predict_parser.add_argument("observations", type=Path)
    predict_parser.add_argument("output_prefix", type=Path)
    score_parser = subparsers.add_parser("score")
    score_parser.add_argument("output_prefix", type=Path)
    score_parser.add_argument("references", type=Path, nargs="+")
    args = parser.parse_args()
    if args.phase == "predict":
        predict(args.observations, args.output_prefix)
    else:
        score(args.references, args.output_prefix)


if __name__ == "__main__":
    main()
