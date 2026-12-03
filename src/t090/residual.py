"""Localize residual errors of the post-hoc interleaved and upstream pipeline."""
from collections import Counter
from pathlib import Path

from src.t087 import binding
from src.t090 import assessment, attribution, provenance


ROOT = Path("research/results/T090")
ARM = "interleaved_nearest_before_row"


def main():
    source = ROOT / "observations.jsonl"
    interleaved = ROOT / "assessment/predictions.jsonl"
    scored = ROOT / "followup_scores.jsonl"
    observations = binding.keyed(binding.read_rows(source))
    spans = binding.keyed(binding.read_rows(interleaved))
    ref = assessment.source_truth()
    records = []
    for outcome in binding.read_rows(scored):
        if outcome["arms"][ARM]["strict_pair"]:
            continue
        ident = outcome["id"]
        reference, observation = ref[ident], observations[ident]
        case = observation["case"]
        views = observation["views"] + spans[ident]["interleaved_views"]
        reason = "numeric_candidate_pool"
        if all(binding.oracle_in_pool(case, reference["expected"])):
            _, title_reads = attribution._observed_oracles(case, reference, views)
            edges = binding.links(case, header_views=views)
            cells = binding._numeric_cells(case)
            valid = [[edge for edge in group if attribution._true_edge(edge, cells, case, i, reference)]
                     for i, group in enumerate(edges)]
            target = provenance._pos(case["row"]["page"], case["row"]["bbox"])
            before = [[edge for edge in group if provenance._pos(edge["header_page"], edge["header_box"]) < target]
                      for group in valid]
            if not all(item["raw_visible_views"] for item in title_reads):
                reason = "source_title_outside_observed_crop"
            elif not all(item["eligible_visible_views"] for item in title_reads):
                reason = "source_title_crop_rejected_by_table_scope"
            elif not all(item["parsed_reference_views"] for item in title_reads):
                reason = "source_title_visible_but_not_parsed"
            elif not all(valid):
                reason = "column_projection_no_correct_link"
            elif not all(before):
                reason = "source_title_filtered_by_row_order"
            else:
                reason = "joint_link_selection"
        records.append({"id": ident, "reason": reason, "stratum": reference["stratum"],
                        "source_partition": observation["source_partition"], "score": outcome["arms"][ARM]})
    binding.write_rows(ROOT / "residual_scores.jsonl", records)
    binding.write_json(ROOT / "residual_summary.json", {"method": ARM, "n": len(observations),
                       "errors": Counter(row["reason"] for row in records),
                       "by_stratum": {stratum: Counter(row["reason"] for row in records if row["stratum"] == stratum)
                                      for stratum in ("missing_header", "repeated_header")},
                       "sources": {str(path): binding.digest(path) for path in (source, interleaved, scored)}})


if __name__ == "__main__":
    main()
