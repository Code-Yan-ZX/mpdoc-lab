"""Decompose T089 row and title failures with separate score-only source oracles."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import pymupdf

from src.t087 import binding
from src.t088.reader import _strict_result


BASE = Path("research/results/T089")
OUT = Path("research/results/T090")
TITLE_COVERAGE = .8
FRAME_IOU = .35


def read_frozen(root=BASE):
    predictions, public, reference = {}, {}, {}
    for branch, cohort in (("independent", root), ("full_remainder", root / "cohort_remainder")):
        files = (
            (predictions, root / branch / "predictions.jsonl"),
            (public, cohort / "cohort_input.jsonl"),
            (reference, cohort / "cohort_reference.jsonl"),
        )
        for output, path in files:
            items = binding.keyed(binding.read_rows(path))
            if output.keys() & items.keys():
                raise ValueError(f"Duplicate partition identity in {path}")
            output.update(items)
    if predictions.keys() != public.keys() or public.keys() != reference.keys():
        raise ValueError("Full-study PDF denominator differs across evidence layers")
    return predictions, public, reference


def _box_coverage(clip, box):
    source = pymupdf.Rect(box)
    return (pymupdf.Rect(clip) & source).get_area() / max(source.get_area(), 1e-6)


def _titles(reference):
    return [
        [item for item in (source, target) if item is not None]
        for source, target in zip(reference["source_headers"], reference["target_headers"], strict=True)
    ]


def _part(reference, page, box):
    parts = [part["bbox"] for part in reference["parts"] if part["page"] == page]
    return max(parts, key=lambda part: (_box_coverage(part, box), binding.iou(part, box)), default=None)


def _same_slot_title(view, box):
    clip = view.get("read_bbox", view.get("bbox"))
    return clip is not None and _box_coverage(clip, box) >= TITLE_COVERAGE


def _recognized_title(view, role, gold):
    frame = view.get("part_bbox")
    return bool(frame and any(
        binding._label_match(role, cell["text"]) > 0 and binding.iou(cell["box"], gold["box"]) >= .5
        for cell in binding._header_texts(view, frame)
    ))


def _eligible(view):
    return not (view.get("caption_number") is not None and view.get("table_match") is False)


def _oracle_view(role, index, title, frame, basis):
    """Construct an evaluation-only title from the frozen source annotation."""
    view_id = f"gold-{index:02d}-{title['page']:03d}-{basis.get('id', 'part')}"
    return basis | {"id": view_id, "page": title["page"], "part_bbox": frame,
                    "rows": [{"bbox": title["box"], "cells": [
                        {"id": f"{view_id}-H", "text": role, "box": title["box"]},
                    ]}]}


def _observed_oracles(case, ref, observations):
    visible_views, full_observed_frames = [], []
    role_receipts = []
    for index, (role, alternatives) in enumerate(zip(case["roles"], _titles(ref), strict=True)):
        raw_visible, eligible_visible, extracted = [], [], []
        relevant_seen_frames = []
        for title in alternatives:
            gold_part = _part(ref, title["page"], title["box"])
            for view in observations:
                frame = view.get("part_bbox")
                if view["page"] != title["page"] or frame is None:
                    continue
                if _same_slot_title(view, title["box"]):
                    raw_visible.append(view["id"])
                    if _eligible(view):
                        eligible_visible.append(view["id"])
                        visible_views.append(_oracle_view(role, index, title, frame, view))
                if _eligible(view) and _recognized_title(view, role, title):
                    extracted.append(view["id"])
                if gold_part is not None and binding.iou(frame, gold_part) >= FRAME_IOU:
                    relevant_seen_frames.append(view["id"])
                    if _eligible(view):
                        full_observed_frames.append(_oracle_view(role, index, title, frame, view))
        role_receipts.append({
            "role": role, "raw_visible_views": sorted(set(raw_visible)), "eligible_visible_views": sorted(set(eligible_visible)),
            "parsed_reference_views": sorted(set(extracted)), "overlapping_table_frames": sorted(set(relevant_seen_frames)),
        })
    return {"visible_titles_same_frames": visible_views, "all_titles_observed_frames": full_observed_frames}, role_receipts


def _all_titles_reference_frames(case, reference):
    views = []
    for index, (role, alternatives) in enumerate(zip(case["roles"], _titles(reference), strict=True)):
        for title in alternatives:
            frame = _part(reference, title["page"], title["box"])
            if frame is not None:
                views.append(_oracle_view(role, index, title, frame, {"id": "ref", "table_match": True}))
    return views


def _outside_reference_table(edge, ref):
    if edge is None:
        return False
    parts = [part["bbox"] for part in ref["parts"] if part["page"] == edge["header_page"]]
    return not any(_box_coverage(frame, edge["header_box"]) >= TITLE_COVERAGE for frame in parts)


def _true_edge(edge, cell_map, case, role, reference):
    if edge is None:
        return False
    source_match = any(
        item["page"] == edge["header_page"] and binding.iou(item["box"], edge["header_box"]) >= .5
        for item in _titles(reference)[role]
    )
    cell_match = binding.check_candidate(case, cell_map.get(edge["candidate_id"]), reference["expected"][role])[1]
    return source_match and cell_match


def _oracle_result(case, reference, views):
    result = binding.select(case, header_views=views)
    return {"assignment": result, **_strict_result(result, case, reference)}


def evaluate(public, row_record, ref, observations=None):
    chosen = row_record["arms"]["native_caption"]
    case = public | chosen["case"]
    baseline = _strict_result(chosen["prediction"], case, ref)
    numeric = all(binding.oracle_in_pool(case, ref["expected"]))
    known_sources = _all_titles_reference_frames(case, ref)
    actual_target_frame = case.get("target_part")
    true_target_frame = _part(ref, ref["row"]["page"], ref["row"]["bbox"])
    oracle_case = case
    if true_target_frame is not None and actual_target_frame is not None:
        oracle_case = case | {"target_part": actual_target_frame | {"bbox": true_target_frame}}
    oracles = {
        "all_titles_reference_source_frame": _oracle_result(case, ref, known_sources),
        "all_titles_reference_both_frames": _oracle_result(oracle_case, ref, known_sources),
    }
    diagnosis = None
    if not numeric:
        failure = "numeric_candidate_pool"
    elif baseline["strict_pair"]:
        failure = "strict_correct"
    else:
        failure = "header_or_column_assignment_unresolved"
    wrong_scope = [_outside_reference_table(edge, ref) for edge in chosen["prediction"]["edges"]]
    if observations is not None:
        additional, diagnosis = _observed_oracles(case, ref, observations)
        oracles.update({name: _oracle_result(case, ref, views) for name, views in additional.items()})
        current = binding.links(case, header_views=observations)
        map_cells = binding._numeric_cells(case)
        for index, edges in enumerate(current):
            diagnosis[index]["correct_link_exists"] = any(_true_edge(edge, map_cells, case, index, ref) for edge in edges)
            diagnosis[index]["selected_title_outside_reference_scope"] = wrong_scope[index]
        if failure == "header_or_column_assignment_unresolved":
            if not all(item["raw_visible_views"] for item in diagnosis):
                failure = "source_title_outside_observed_crop"
            elif not all(item["eligible_visible_views"] for item in diagnosis):
                failure = "source_title_crop_rejected_by_table_scope"
            elif not all(item["parsed_reference_views"] for item in diagnosis):
                failure = "source_title_visible_but_not_parsed"
            elif not all(item["correct_link_exists"] for item in diagnosis):
                failure = "column_projection_no_correct_link"
            else:
                failure = "joint_link_selection"
    return {"id": public["id"], "stratum": ref["stratum"], "numeric_pair_in_pool": numeric,
            "baseline": baseline, "oracle": oracles, "failure_stage": failure, "observed_title_roles": diagnosis,
            "selected_title_outside_reference_scope": wrong_scope,
            "target_page_matches_reference": bool(case.get("row") and case["row"]["page"] == ref["row"]["page"])}


def summarize(rows):
    failures = Counter(item["failure_stage"] for item in rows)
    source_errors = Counter()
    controls = Counter()
    gained, lost = Counter(), Counter()
    for item in rows:
        baseline = item["baseline"]["strict_pair"]
        for name, result in item["oracle"].items():
            exact = result["strict_pair"]
            controls[name] += exact
            gained[name] += bool(exact and not baseline)
            lost[name] += bool(baseline and not exact)
        if not baseline and item["numeric_pair_in_pool"]:
            for outside, hit in zip(item["selected_title_outside_reference_scope"],
                                    item["baseline"]["heading_source_hits"], strict=True):
                source_errors["selected_title_outside_all_reference_parts"] += int(outside)
                source_errors["reference_title_not_selected"] += int(not hit)
    return {"documents": len(rows), "both_numeric_values_reachable": sum(row["numeric_pair_in_pool"] for row in rows),
            "strict_baseline": sum(row["baseline"]["strict_pair"] for row in rows),
            "failure_stages": failures, "source_errors_among_numeric_reachable_failures": source_errors,
            "oracle_strict": controls, "wins_vs_baseline": gained, "losses_vs_baseline": lost}


def run(observations_path=None, base=BASE):
    started = perf_counter()
    raw, public, reference = read_frozen(base)
    observations = None if observations_path is None else binding.keyed(binding.read_rows(observations_path))
    if observations is not None and not observations.keys() <= raw.keys():
        raise ValueError("Observation identity outside frozen cohort")
    ids = raw.keys() if observations is None else observations.keys()
    prefix = "oracle_frozen" if observations is None else "oracle_observed" if len(ids) == len(raw) else "oracle_development"
    OUT.mkdir(parents=True, exist_ok=True)
    binding.write_json(OUT / f"{prefix}_freeze.json", {
        "method_sha256": binding.digest(Path(__file__)),
        "observations_sha256": binding.digest(observations_path) if observations_path else None,
        "frozen_t089_sha256": {
            str(base / part / "predictions.jsonl"): binding.digest(base / part / "predictions.jsonl")
            for part in ("independent", "full_remainder")
        },
        "title_crop_coverage_threshold": TITLE_COVERAGE, "source_frame_iou_threshold": FRAME_IOU,
        "oracles_read_annotation": True,
    })
    output = []
    for case_id in ids:
        views = observations[case_id]["views"] if observations is not None else None
        if observations is not None:
            observed_case = observations[case_id]["case"]
            selected = raw[case_id]["arms"]["native_caption"]["case"]
            if any(observed_case.get(key) != selected.get(key) for key in ("row", "target_part")):
                raise ValueError(f"Observation row/frame disagrees with frozen T089 {case_id}")
        output.append(evaluate(public[case_id], raw[case_id], reference[case_id], views))
    result_path = OUT / f"{prefix}_details.jsonl"
    binding.write_rows(result_path, output)
    report = summarize(output)
    binding.write_json(OUT / f"{prefix}_summary.json", report | {
        "details_sha256": binding.digest(result_path), "seconds": perf_counter() - started, "model_calls": 0,
    })
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path)
    run(parser.parse_args().observations)
