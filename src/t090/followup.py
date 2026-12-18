"""Measure composition, region budgets, and depth recovery after the locked study."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import pymupdf

from src.t087 import binding
from src.t088 import reader
from src.t089 import study
from src.t090 import assessment, provenance


ROOT = Path("research/results/T090")
DEPTH = 72


def nearest_before_row(case, views):
    row = case["row"]
    groups = binding.links(case, header_views=views)
    if not row:
        return provenance._select(groups, case["roles"])
    end = provenance._pos(row["page"], row["bbox"])
    end_order = provenance._page_order(row["page"], row["bbox"])
    earlier = provenance._subset(groups, lambda edge: provenance._pos(edge["header_page"], edge["header_box"]) < end)
    return provenance._select(earlier, case["roles"], lambda edge: (
        end_order - provenance._page_order(edge["header_page"], edge["header_box"]),))


def deep_local(case, views, span_reader):
    target, row = case["target_part"], case["row"]
    candidates = [view for view in views if view["part_id"] == target["id"] and view["page"] == row["page"]]
    if not candidates:
        return []
    view = max(candidates, key=lambda item: item["read_bbox"][3])
    x0, y0, x1, _ = target["bbox"]
    with pymupdf.open(case["pdf"]) as document:
        page = document[row["page"] - 1]
        bounds = pymupdf.Rect(x0, y0, x1, min(y0 + DEPTH, row["bbox"][1] - .25)) & page.rect
        if bounds.is_empty or bounds.y1 <= view["read_bbox"][3]:
            return []
        probe = view | {"id": view["id"] + "-deep", "bbox": list(bounds), "read_bbox": list(bounds)}
        return [span_reader.read_spans(document, probe, case["roles"], interleaved=True)]


def predict(observation, spans, span_reader):
    case, views = observation["case"], observation["views"]
    enriched = views + spans
    interleaved = binding.select(case, header_views=enriched)
    outcomes = {
        "baseline": (observation["baseline"], views),
        "interleaved": (interleaved, views),
        "nearest_before_row": (nearest_before_row(case, views), views),
        "interleaved_nearest_before_row": (nearest_before_row(case, enriched), views),
    }
    for budget in assessment.BUDGETS:
        selected = [v for group in assessment.rank_probes(views, case)[:budget] for v in group] if case["row"] else []
        admitted = {v["id"] for v in selected}
        combined = selected + [span for span in spans if span["id"].removesuffix("-tight") in admitted]
        outcomes[f"interleaved_top_{budget}"] = (binding.select(case, header_views=combined), selected)
    deep = deep_local(case, views, span_reader) if case["row"] and not all(interleaved["candidate_ids"]) else []
    outcomes["interleaved_deep_on_abstention"] = (binding.select(case, header_views=enriched + deep), views + deep)
    return {"id": case["id"], "source_partition": observation["source_partition"],
            "case": {k: case[k] for k in ("id", "row", "target_part")}, "deep_regions": len(deep),
            "expanded": deep, "stress_interleaved": assessment.stress(case, enriched, interleaved),
            "arms": {name: {"prediction": value, "cost": assessment.observations_cost(regions)}
                     for name, (value, regions) in outcomes.items()}}


def score(predictions, gold):
    rows = []
    for item in predictions:
        ref = gold[item["id"]]
        row = {k: item[k] for k in ("id", "source_partition", "deep_regions")}
        row["stratum"] = ref["stratum"]
        row["stress"] = {k: v for k, v in item["stress_interleaved"].items() if k != "renamed_prediction"}
        row["arms"] = {key: reader._strict_result(arm["prediction"], item["case"], ref) | {"cost": arm["cost"]}
                       for key, arm in item["arms"].items()}
        rows.append(row)
    result = {}
    for group in ("all", "development", "locked", "missing_header", "repeated_header"):
        subset = [row for row in rows if group in ("all", row["source_partition"], row["stratum"])]
        if not subset:
            continue
        baseline = [row["arms"]["baseline"]["strict_pair"] for row in subset]
        interleaved = [row["arms"]["interleaved"]["strict_pair"] for row in subset]
        result[group] = {"n": len(subset), "deep_regions": sum(row["deep_regions"] for row in subset),
                         "stress": {key: sum(row["stress"][key] for row in subset) for key in subset[0]["stress"]},
                         "arms": {}}
        for name in subset[0]["arms"]:
            arm = [row["arms"][name] for row in subset]
            strict = [case["strict_pair"] for case in arm]
            result[group]["arms"][name] = {
                "strict": sum(strict), "both_numeric_sources": sum(all(case["value_source_hits"]) for case in arm),
                "title_hits": sum(sum(case["heading_source_hits"]) for case in arm),
                **{key: sum(case["cost"][key] for case in arm) for key in ("regions", "words", "area_pt2")},
                "against_baseline": study.paired(strict, baseline), "against_interleaved": study.paired(strict, interleaved),
            }
    return rows, result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("predict", "score"))
    args = cli.parse_args()
    raw = ROOT / "followup_predictions.jsonl"
    if args.stage == "predict":
        observations = ROOT / "observations.jsonl"
        revised = ROOT / "assessment/predictions.jsonl"
        records = binding.read_rows(observations)
        spans = binding.keyed(binding.read_rows(revised))
        if len(records) != 456 or set(spans) != {item["id"] for item in records}:
            raise ValueError("The exploration requires the complete frozen set")
        span_reader = assessment.interleaved_module()
        start = perf_counter()
        binding.write_rows(raw, (predict(item, spans[item["id"]]["interleaved_views"], span_reader) for item in records))
        binding.write_json(ROOT / "followup_freeze.json", {"seconds": perf_counter() - start, "depth_pt": DEPTH,
                           "design": "post-hoc composition, cached region limits, and one deeper local area on abstention",
                           "sha256": {str(p): binding.digest(p) for p in (observations, revised, Path(__file__), raw)}})
    else:
        freeze = json.loads((ROOT / "followup_freeze.json").read_text(encoding="utf-8"))
        if any(binding.digest(Path(path)) != digest for path, digest in freeze["sha256"].items()):
            raise ValueError("Frozen follow-up evidence changed")
        rows, summary = score(binding.read_rows(raw), assessment.source_truth())
        binding.write_rows(ROOT / "followup_scores.jsonl", rows)
        binding.write_json(ROOT / "followup_summary.json", summary)
        print(json.dumps({name: {key: arm["strict"] for key, arm in group["arms"].items()}
                          for name, group in summary.items()}))


if __name__ == "__main__":
    main()
