"""Score the shared four-page external comparison at numeric answer resolution."""
from collections import Counter
import argparse
import json
from pathlib import Path

from src.t087 import binding
from src.t088 import reader
from src.t089 import study


ROOT = Path("research/results/T090")
PREVIOUS = Path("research/results/T089")


def correct(values, reference):
    return values is not None and len(values) == 2 and all(
        binding.exact_value(value, gold["value"]) for value, gold in zip(values, reference["expected"], strict=True)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    prefix = "ovis_pilot" if args.pilot else "ovis"
    plan = ROOT / f"{prefix}_cohort.jsonl"
    old = ROOT / "observations.jsonl"
    revised = ROOT / "assessment/predictions.jsonl"
    raw = ROOT / f"{prefix}_predictions.jsonl"
    if args.pilot:
        first = ROOT / "ovis_predictions.jsonl"
        second = ROOT / "ovis_balanced_repeated/ovis_predictions.jsonl"
        actual = binding.keyed(binding.read_rows(first) + binding.read_rows(second))
        selected_ids = [row["id"] for row in binding.read_rows(plan)]
        if any(key not in actual for key in selected_ids):
            raise ValueError("Balanced external comparison is still missing predictions")
        binding.write_rows(raw, (actual[key] for key in selected_ids))
    refs = PREVIOUS / "cohort_remainder/cohort_reference.jsonl"
    questions = binding.keyed(binding.read_rows(plan))
    outputs = binding.keyed(binding.read_rows(raw))
    per_stratum = 4 if args.pilot else 12
    if outputs.keys() != questions.keys() or len(questions) != 2 * per_stratum:
        raise ValueError("External prediction denominator is incomplete")
    truth = binding.keyed(binding.read_rows(refs))
    if Counter(truth[key]["stratum"] for key in questions) != {"missing_header": per_stratum, "repeated_header": per_stratum}:
        raise ValueError("External comparison's two strata are unbalanced")
    visible = {row["id"]: row for row in binding.read_rows(old) if row["id"] in questions}
    added = {row["id"]: row for row in binding.read_rows(revised) if row["id"] in questions}
    rows = []
    for doc, public in questions.items():
        observation = visible[doc]
        case = observation["case"]
        original = [view for view in observation["views"] if view["page"] in public["pages"]]
        derived = [view for view in added[doc]["interleaved_views"] if view["page"] in public["pages"]]
        cells = binding._numeric_cells(case)
        reference = truth[doc]
        scores = {}
        for arm, available in (("native_T089", original), ("native_interleaved", original + derived)):
            chosen = binding.select(case, header_views=available)
            selected = [cells.get(key) for key in chosen["candidate_ids"]]
            values = [cell["value"] if cell else None for cell in selected]
            scores[arm] = {"two_values": correct(values, reference),
                           "exact_physical": reader._strict_result(chosen, case, reference)["strict_pair"],
                           "value": values, "selected_row_page": case["row"]["page"]}
        ovis = outputs[doc]
        if ovis["candidate_pages"] != public["pages"]:
            raise ValueError(f"Window differs for {doc}")
        answer = ovis["prediction"]
        value = answer["value"] if answer else None
        pages = answer["pages"] if answer else []
        scores["ovis"] = {"two_values": correct(value, reference),
                          "exact_physical": None, "value": value, "table_source_pages": pages,
                          "gold_numeric_page_in_declared_table_pages": reference["row"]["page"] in pages}
        rows.append({"id": doc, "stratum": reference["stratum"], "pages": public["pages"], "arms": scores,
                     "true_row_page_in_window": reference["row"]["page"] in public["pages"],
                     "origin_heading_page_in_window": all(h["page"] in public["pages"] for h in reference["source_headers"]),
                     "native_admitted_header_words": sum(view["words"] for view in original),
                     "ovis_status": ovis["status"], "ovis_requests": len(ovis["cost"])})
    totals = {}
    for group in ("all", "missing_header", "repeated_header"):
        items = [row for row in rows if group in ("all", row["stratum"])]
        ovis_right = [row["arms"]["ovis"]["two_values"] for row in items]
        totals[group] = {"n": len(items), "true_row_page_in_window": sum(r["true_row_page_in_window"] for r in items),
                         "origin_heading_page_in_window": sum(r["origin_heading_page_in_window"] for r in items),
                         "strict_source_score_available_for_ovis": False,
                         "ovis_parser_status": Counter(r["ovis_status"] for r in items),
                         "native_admitted_header_words": sum(r["native_admitted_header_words"] for r in items)}
        for arm in rows[0]["arms"]:
            predictions = [row["arms"][arm] for row in items]
            totals[group][arm] = {"two_values": sum(r["two_values"] for r in predictions)}
            if arm != "ovis":
                totals[group][arm]["exact_physical"] = sum(r["exact_physical"] for r in predictions)
                totals[group][arm]["against_ovis"] = study.paired([r["two_values"] for r in predictions], ovis_right)
            else:
                totals[group][arm]["right_values_and_row_page_in_declared_table_pages"] = sum(
                    r["two_values"] and r["gold_numeric_page_in_declared_table_pages"] for r in predictions)
    calls = [call for row in outputs.values() for call in row["cost"]]
    summary = {"groups": totals, "requests": len(calls), "actual_image_reads": sum(call["image_reads"] for call in calls),
               "image_pixels": sum(call["pixels"] for call in calls),
               "sum_request_seconds": sum(call["seconds"] for call in calls),
               "finish": Counter(call["finish"] for call in calls), "http_status": Counter(call["http_status"] for call in calls),
               "usage": {field: sum((call["usage"] or {}).get(field, 0) for call in calls)
                         for field in ("prompt_tokens", "completion_tokens", "total_tokens")},
               "sources": {str(path): binding.digest(path) for path in (plan, old, revised, raw, refs)}}
    binding.write_rows(ROOT / f"{prefix}_comparison_scores.jsonl", rows)
    binding.write_json(ROOT / f"{prefix}_comparison_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
