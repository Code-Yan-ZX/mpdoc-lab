"""Recover source-grounded column titles inside already selected PDF strips."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter
import re
import unicodedata

import pymupdf

from src.t087 import binding


OUT = Path("research/results/T088")
MODES = ("unfiltered", "same_line", "multiline")
ALL_MODES = (*MODES, "interleaved")
MAX_HEADER_LINES = 3


def _surface_key(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"[^\w%<>=≤≥]+|_", "", text, flags=re.UNICODE)


def _union(boxes):
    return [min(box[axis] for box in boxes) for axis in range(2)] + [
        max(box[axis] for box in boxes) for axis in range(2, 4)
    ]


def _word_box(word):
    return tuple(word[:4])


def _mid(box, axis):
    return (box[axis] + box[axis + 2]) / 2


def _height(box):
    return box[3] - box[1]


def _physical_lines(words):
    lines = []
    for word in sorted(words, key=lambda word: (_mid(word, 1), word[0])):
        if not lines:
            lines.append([word])
            continue
        anchor = lines[-1][0]
        if abs(_mid(anchor, 1) - _mid(word, 1)) <= .5 * min(_height(anchor), _height(word)):
            lines[-1].append(word)
        else:
            lines.append([word])
    return [sorted(line, key=lambda word: (word[0], word[1])) for line in lines]


def _read_words(document, view):
    crop = pymupdf.Rect(view.get("read_bbox", view["bbox"]))
    exclusion = view.get("exclude_bbox")
    if exclusion:
        crop.y1 = min(crop.y1, exclusion[1])
    if crop.is_empty:
        return []
    return document[view["page"] - 1].get_text("words", clip=crop)


def _fragments(lines, wanted):
    """Keep consecutive word spans which can form contiguous pieces of one title."""
    fragments = []
    for line in lines:
        candidates = []
        for start in range(len(line)):
            for stop in range(start, len(line)):
                if stop > start:
                    gap = line[stop][0] - line[stop - 1][2]
                    if gap > .9 * max(_height(line[stop]), _height(line[stop - 1])):
                        break
                words = line[start:stop + 1]
                text = " ".join(word[4] for word in words)
                key = _surface_key(text)
                if not key:
                    continue
                if key not in wanted:
                    break
                candidates.append({"text": text, "key": key, "box": _union(words),
                                   "words": [{"text": word[4], "box": _word_box(word)} for word in words]})
        fragments.append(candidates)
    return fragments


def _aligned(upper, lower):
    height = min(_height(upper), _height(lower))
    gap = lower[1] - upper[3]
    align = min(abs(upper[0] - lower[0]), abs(upper[2] - lower[2]), abs(_mid(upper, 0) - _mid(lower, 0)))
    overlap = min(upper[2], lower[2]) - max(upper[0], lower[0])
    return -0.25 * height <= gap <= 1.25 * height and (align <= .45 * height or overlap > 0)


def _title_spans(lines, role, max_lines, line_hop):
    wanted = _surface_key(role)
    if not wanted:
        return []
    fragments = _fragments(lines, wanted)
    spans = {}

    def extend(pieces, line_index, prefix):
        if prefix == wanted:
            text = " ".join(piece["text"] for piece in pieces)
            if binding._label_match(role, text) > 0:
                box = _union([piece["box"] for piece in pieces])
                spans[tuple(box)] = {"text": text, "box": box, "support_words": [
                    word for piece in pieces for word in piece["words"]
                ]}
            return
        if len(pieces) >= max_lines or line_index + 1 >= len(fragments):
            return
        for following in range(line_index + 1, min(len(fragments), line_index + 1 + line_hop)):
            for candidate in fragments[following]:
                joined = prefix + candidate["key"]
                if wanted.startswith(joined) and _aligned(pieces[-1]["box"], candidate["box"]):
                    extend([*pieces, candidate], following, joined)

    for line_index, candidates in enumerate(fragments):
        for candidate in candidates:
            if wanted.startswith(candidate["key"]):
                extend([candidate], line_index, candidate["key"])
    return [spans[box] for box in sorted(spans, key=lambda box: (box[1], box[0], box[3], box[2]))]


def _evidence_view(view, mode, rows, count):
    return view | {"id": f"{view['id']}-{mode}", "rows": rows, "words": count,
                   "parent_view_id": view["id"], "reader_mode": mode}


def match_spans(words, roles, *, multiline=True, interleaved=False):
    """Return literal source spans on pre-read words with their original boxes."""
    lines = _physical_lines(words)
    depth = MAX_HEADER_LINES if multiline else 1
    hop = 3 if interleaved else 1
    return [cell for role in sorted(set(roles)) for cell in _title_spans(lines, role, depth, hop)]


def read_spans(document, probe, roles, *, multiline=True, interleaved=False, words=None):
    """Read a supplied shared clip, or use already acquired PyMuPDF words."""
    if words is None:
        words = _read_words(document, probe)
    mode = ("interleaved" if interleaved else "multiline") if multiline else "same_line"
    candidates = match_spans(words, roles, multiline=multiline, interleaved=interleaved)
    rows = [
        {"bbox": cell["box"], "cells": [cell | {"id": f"{probe['id']}-{mode}-H{index:02d}"}]}
        for index, cell in enumerate(candidates, 1)
    ]
    return _evidence_view(probe, mode, rows, len(words))


def augment_modes(case, document, modes=MODES):
    """Reread the same physical strips and return supplemental views per reader."""
    if any(mode not in ALL_MODES for mode in modes):
        raise ValueError("Unknown title reader mode")
    outputs = {mode: [] for mode in modes}
    if case.get("row") is None:
        return outputs
    for view in binding._header_views(case):
        words = _read_words(document, view)
        if not words:
            continue
        if "unfiltered" in outputs:
            from src.t087.evidence import row_groups

            rows = row_groups(words, f"{view['id']}-unfiltered-")
            outputs["unfiltered"].append(_evidence_view(view, "unfiltered", rows, len(words)))
        for mode in ("same_line", "multiline", "interleaved"):
            if mode not in outputs:
                continue
            matched = read_spans(document, view, case["roles"], multiline=mode != "same_line",
                                 interleaved=mode == "interleaved", words=words)
            if matched["rows"]:
                outputs[mode].append(matched)
    return outputs


def augment(case, document):
    """Provide tight literal title spans, including aligned continuation lines."""
    return augment_modes(case, document, ("multiline",))["multiline"]


def _strict_result(result, case, reference):
    cells = binding._numeric_cells(case)
    value_hits, heading_hits = [], []
    for index, (cell_id, edge) in enumerate(zip(result["candidate_ids"], result["edges"], strict=True)):
        value_hits.append(binding.check_candidate(case, cells.get(cell_id), reference["expected"][index])[1])
        valid_headings = [heading for heading in (
            reference["source_headers"][index], reference["target_headers"][index],
        ) if heading]
        heading_hits.append(bool(edge and any(
            edge["header_page"] == heading["page"] and binding.iou(edge["header_box"], heading["box"]) >= .5
            for heading in valid_headings
        )))
    return {"value_source_hits": value_hits, "heading_source_hits": heading_hits,
            "strict_pair": all(value_hits) and all(heading_hits)}


def _score(rows, reference, modes):
    reference = binding.keyed(reference)
    if reference.keys() != {row["id"] for row in rows}:
        raise ValueError("Reader and reference denominators differ")
    summaries = {mode: Counter() for mode in ("baseline", *modes)}
    detail = []
    for row in rows:
        gt = reference[row["id"]]
        case = row["case"]
        pool_has_both = all(binding.oracle_in_pool(case, gt["expected"]))
        strict = {mode: _strict_result(result, case, gt) for mode, result in row["arms"].items()}
        baseline = strict["baseline"]["strict_pair"]
        for mode, score in strict.items():
            pair = score["strict_pair"]
            summaries[mode].update(cases=1, both_numeric_candidates=pool_has_both,
                                   strict_pairs=pair, heading_hits=sum(score["heading_source_hits"]),
                                   win_vs_baseline=pair and not baseline, loss_vs_baseline=baseline and not pair,
                                   strict_pairs_without_repeated_heading=pair and gt["stratum"] == "missing_header")
        detail.append({"id": row["id"], "stratum": gt["stratum"], "numeric_pool_pair": pool_has_both,
                       "arms": strict})
    return detail, summaries


def run(include_interleaved=False):
    started = perf_counter()
    binding_sources = (binding.EVIDENCE, binding.HEADER_VIEWS)
    modes = ALL_MODES if include_interleaved else MODES
    prefix = "reader_interleaved" if include_interleaved else "reader"
    binding.write_json(OUT / f"{prefix}_freeze.json", {
        "reader_sha256": binding.digest(Path(__file__)),
        "shared_sources": {str(path): binding.digest(path) for path in binding_sources},
        "arms": ["baseline", *modes], "roi": "exact T087 physical strips",
        "interleaved_followup": include_interleaved,
        "metric": "two physical title boxes and two physical numeric source boxes plus exact values",
        "region_cost": "one native reread per eligible original nonempty strip, reused across variants",
    })
    output = []
    for case in binding.load_evidence():
        if binding.digest(Path(case["pdf"])) != case["pdf_sha256"]:
            raise ValueError(f"PDF source differs: {case['id']}")
        original = binding._header_views(case)
        with pymupdf.open(case["pdf"]) as document:
            new = augment_modes(case, document, modes)
        arms = {"baseline": binding.select(case)}
        for mode, additional in new.items():
            views = original + additional
            current = binding.select(case, header_views=views)
            reversed_roles = binding.select(case, header_views=views, roles=case["roles"][::-1])
            if current["candidate_ids"] != reversed_roles["candidate_ids"][::-1]:
                raise ValueError(f"Role swap changed physical assignment for {case['id']}, {mode}")
            arms[mode] = current
        source = {key: case.get(key) for key in ("id", "row", "target_part")}
        output.append({"id": case["id"], "case": source, "strips": len(original),
                       "new_view_counts": {mode: len(views) for mode, views in new.items()}, "arms": arms})
    predictions = OUT / f"{prefix}_predictions.jsonl"
    binding.write_rows(predictions, output)
    detail, summaries = _score(output, binding.read_rows(binding.REFERENCE), modes)
    binding.write_rows(OUT / f"{prefix}_scores.jsonl", detail)
    binding.write_json(OUT / f"{prefix}_summary.json", {
        "summaries": summaries, "seconds": perf_counter() - started,
        "original_strips": sum(row["strips"] for row in output),
        "prediction_sha256": binding.digest(predictions), "added_physical_area_pt2": 0,
        "model_calls": 0, "new_gpus": 0,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interleaved", action="store_true")
    run(parser.parse_args().interleaved)
