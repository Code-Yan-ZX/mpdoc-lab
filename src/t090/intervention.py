"""Test changed title semantics under fixed row coordinates and query roles."""
from collections import Counter
import json
from pathlib import Path

from src.t087 import binding
from src.t088 import reader


ROOT = Path("research/results/T090")
PREVIOUS = Path("research/results/T089")


def evidence_for_edge(edge, roles, views, index):
    by_id = {view["id"]: view for view in views}
    view = by_id[edge["header_id"]]
    for cell in binding._header_texts(view, view["part_bbox"]):
        if cell["id"] == edge["header_cell_id"] and cell["box"] == edge["header_box"]:
            if binding._label_match(roles[index], cell["text"]) == 1.:
                return view, cell
    return None


def small_view(view, cell, index, text):
    used = cell | {"text": text, "id": f"source_cell_{index}"}
    return view | {"id": f"observed_title_{index}", "rows": [{"bbox": used["box"], "cells": [used]}]}


def score_case(observed, nested, reference):
    case = observed["case"]
    arm = nested["arms"]["word_spans_same_crops"]
    planned = arm["prediction"]
    if not all(planned["candidate_ids"]):
        return None, "incomplete_binding"
    available = observed["views"] + nested["interleaved_views"]
    facts = [evidence_for_edge(edge, case["roles"], available, index)
             for index, edge in enumerate(planned["edges"])]
    if not all(facts):
        return None, "incomplete_literal_title"
    sight = [view for view, _ in facts]
    if sight[0]["page"] != sight[1]["page"] or sight[0]["part_bbox"] != sight[1]["part_bbox"]:
        return None, "different_title_frames"
    raw_titles = [cell["text"] for _, cell in facts]
    if raw_titles[0] == raw_titles[1]:
        return None, "same_title_content"
    base = [small_view(view, cell, i, raw_titles[i]) for i, (view, cell) in enumerate(facts)]
    swapped_views = [small_view(view, cell, i, raw_titles[1-i]) for i, (view, cell) in enumerate(facts)]
    physical = binding.select(case, header_views=base)
    if physical["candidate_ids"] != planned["candidate_ids"]:
        return None, "filtered_original_changes_binding"
    altered = binding.select(case, header_views=swapped_views)
    without_titles = binding.select(case, header_views=[])
    evidence_changed = altered["candidate_ids"] == physical["candidate_ids"][::-1]
    original_truth = reader._strict_result(physical, case, reference)["strict_pair"]
    return {"id": case["id"], "source_partition": observed["source_partition"], "titles": raw_titles,
            "selected_titles": [{"page": view["page"], "box": cell["box"]} for view, cell in facts],
            "reference_correct_on_original": original_truth, "treatment_swaps_cell_ids": evidence_changed,
            "without_titles_abstains": without_titles["candidate_ids"] == [None, None],
            "original_choice": physical["candidate_ids"], "do_title_swap_choice": altered["candidate_ids"]}, None


def main():
    observed = ROOT / "observations.jsonl"
    predictions = ROOT / "assessment/predictions.jsonl"
    merged = binding.keyed(binding.read_rows(predictions))
    truth = binding.keyed(binding.read_rows(PREVIOUS / "cohort_reference.jsonl") +
                         binding.read_rows(PREVIOUS / "cohort_remainder/cohort_reference.jsonl"))
    reasons = Counter()
    retained = []
    for row in binding.read_rows(observed):
        evaluated, skipped = score_case(row, merged[row["id"]], truth[row["id"]])
        if skipped:
            reasons[skipped] += 1
        else:
            retained.append(evaluated)
    binding.write_rows(ROOT / "title_intervention_scores.jsonl", retained)
    summary = {"total": len(retained) + sum(reasons.values()), "applicability_exclusions": reasons,
               "eligible": len(retained), "conditional_original_correct": sum(row["reference_correct_on_original"] for row in retained),
               "swaps_physical_numeric_sources": sum(row["treatment_swaps_cell_ids"] for row in retained),
               "original_and_swap_correct": sum(row["reference_correct_on_original"] and row["treatment_swaps_cell_ids"] for row in retained),
               "abstains_without_two_title_observations": sum(row["without_titles_abstains"] for row in retained),
               "method": "Swap two literal native heading fields taken from the same observed source frame. Text-only "
                         "intervention; the original numeric row and query roles remain fixed.",
               "sources": {str(path): binding.digest(path) for path in (observed, predictions)}}
    binding.write_json(ROOT / "title_intervention_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
