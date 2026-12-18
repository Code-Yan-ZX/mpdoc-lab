"""Controlled resampling, header reading, and representation stress on T089 sources."""
import argparse
from collections import Counter, defaultdict
import importlib.util
import json
from pathlib import Path
from random import Random
from time import perf_counter

import pymupdf

from src.t087 import binding
from src.t088 import reader
from src.t089 import study
from src.t090 import binding_geometry


HERE = Path("research/results/T090")
PREVIOUS = Path("research/results/T089")
INTERLEAVED = Path("research/results/T088/reader_interleaved_source.py")
TOP_RESERVE = 52
SIDE_MARGIN = 8
LIMIT_RECOVERY = 2
BUDGETS = (1, 2, 4)


def interleaved_module():
    spec = importlib.util.spec_from_file_location("t090_interleaved", INTERLEAVED)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def observations_cost(views):
    return {"regions": len(views), "words": sum(view["words"] for view in views),
            "area_pt2": sum(pymupdf.Rect(view["read_bbox"]).get_area() for view in views)}


def rank_probes(views, case):
    page = case["row"]["page"]
    target = case["target_part"]
    groups = defaultdict(list)
    for view in views:
        groups[view.get("parent_view_id", view["id"])].append(view)
    return sorted(groups.values(), key=lambda group: (
        group[0]["part_id"] != target["id"], not group[0].get("table_match"),
        group[0]["page"] > page, abs(group[0]["page"] - page), group[0]["page"], group[0]["id"]
    ))


def observed_spans(case, views, document, interleaved):
    extra, words = [], 0
    for view in views:
        recovered = interleaved.read_spans(document, view, case["roles"], interleaved=True)
        words += recovered["words"]
        if recovered["rows"]:
            extra.append(recovered | {"id": view["id"] + "-tight"})
    return extra, words


def earlier_wide(case, views, document, interleaved):
    eligible = [group for group in rank_probes(views, case)
                if group[0]["page"] <= case["row"]["page"]
                and (group[0].get("caption_number") is None or group[0].get("table_match"))]
    output = []
    for group in eligible[:LIMIT_RECOVERY]:
        view = group[0]
        page = document[view["page"] - 1]
        part = pymupdf.Rect(view["part_bbox"])
        old = pymupdf.Rect(view["read_bbox"])
        bounds = pymupdf.Rect(max(page.rect.x0, part.x0 - SIDE_MARGIN),
                              max(page.rect.y0, min(part.y0, old.y0) - TOP_RESERVE),
                              min(page.rect.x1, part.x1 + SIDE_MARGIN),
                              min(page.rect.y1, max(old.y1, part.y0 + 34))) & page.rect
        if view["page"] == case["row"]["page"]:
            bounds.y1 = min(bounds.y1, case["row"]["bbox"][1] - .25)
        if bounds.is_empty:
            continue
        probe = view | {"id": view["id"] + "-wide", "bbox": list(bounds), "read_bbox": list(bounds)}
        output.append(interleaved.read_spans(document, probe, case["roles"], interleaved=True))
    return output


def tuple_sources(result):
    def position(edge):
        return (edge["cell_page"], tuple(edge["cell_box"]), edge["header_page"], tuple(edge["header_box"])) if edge else None
    return tuple(position(edge) for edge in result["edges"])


def renamed(case, views):
    random = Random(f"t090-label-renaming:{case['id']}")
    changed_views = []
    numbers = list(range(len(views)))
    random.shuffle(numbers)
    for number, view in zip(numbers, views, strict=True):
        name = f"Anonymous{number:02d}"
        rows = [line | {"cells": [cell | {"id": f"{name}-{i}-{j}"} for j, cell in enumerate(line["cells"])]}
                for i, line in enumerate(view["rows"])]
        changed_views.append(view | {"id": name, "rows": rows})
    random.shuffle(changed_views)
    if not case["row"]:
        return case, changed_views
    original = case["row"]["cells"]
    numbers = list(range(len(original)))
    random.shuffle(numbers)
    cells = [cell | {"id": f"N{number:02d}"} for number, cell in zip(numbers, original, strict=True)]
    random.shuffle(cells)
    return case | {"row": case["row"] | {"cells": cells}}, changed_views


def stress(case, views, prediction):
    role_flip = binding.select(case, header_views=views, roles=case["roles"][::-1])
    order_reverse = binding.select(case, header_views=views[::-1])
    relabelled_case, relabelled_views = renamed(case, views)
    relabel = binding.select(relabelled_case, header_views=relabelled_views)
    original = tuple_sources(prediction)
    return {"nonempty_pair": all(prediction["candidate_ids"]),
            "role_swap_same_physical": tuple_sources(role_flip)[::-1] == original,
            "reverse_same_physical": tuple_sources(order_reverse) == original,
            "rename_same_physical": tuple_sources(relabel) == original,
            "renamed_prediction": relabel}


def predict(row, interleaved):
    case, views = row["case"], row["views"]
    frozen = row["baseline"]
    reuse = binding.select(case, header_views=views)
    if reuse != frozen:
        raise ValueError(f"Failed to reconstruct frozen baseline for {case['id']}")
    initial = views[:row["original_count"]]
    outcomes = {"baseline": (frozen, views), "without_padding": (binding.select(case, header_views=initial), initial)}
    visible = {}
    if case["row"]:
        with pymupdf.open(case["pdf"]) as document:
            recovered, words = observed_spans(case, views, document, interleaved)
            wide = earlier_wide(case, views, document, interleaved) if not all(frozen["candidate_ids"]) else []
        groups = rank_probes(views, case)
        visible = {f"top_{count}_segments": [v for layer in groups[:count] for v in layer] for count in BUDGETS}
    else:
        recovered, words, wide = [], 0, []
        visible = {f"top_{count}_segments": [] for count in BUDGETS}
    enriched = views + recovered
    wide_views = views + wide
    outcomes.update({
        "word_spans_same_crops": (binding.select(case, header_views=enriched), views),
        "word_spans_plus_landmark": (binding_geometry.select(case, enriched, mode="landmark"), views),
        "two_earlier_wide_strips": (binding.select(case, header_views=wide_views), wide_views),
    })
    outcomes.update({name: (binding.select(case, header_views=material), material) for name, material in visible.items()})
    measurements = {name: {"prediction": item, "cost": observations_cost(cost)} for name, (item, cost) in outcomes.items()}
    return {"id": row["id"], "source_partition": row["source_partition"],
            "case": {key: case[key] for key in ("id", "row", "target_part")},
            "arms": measurements, "stress": stress(case, views, frozen),
            "reread_words_in_same_views": words, "wide_observations": wide, "interleaved_views": recovered}


def source_truth():
    return binding.keyed(binding.read_rows(PREVIOUS / "cohort_reference.jsonl") +
                         binding.read_rows(PREVIOUS / "cohort_remainder/cohort_reference.jsonl"))


def run(source, output):
    output.mkdir(exist_ok=True)
    script = interleaved_module()
    files = (source, Path(__file__), INTERLEAVED, Path(binding.__file__), Path(binding_geometry.__file__))
    took = perf_counter()
    rows = binding.read_rows(source)
    prediction = output / "predictions.jsonl"
    binding.write_rows(prediction, (predict(row, script) for row in rows))
    binding.write_json(output / "freeze.json", {"files": {str(path): binding.digest(path) for path in files},
               "prediction_sha256": binding.digest(prediction), "wall_seconds": perf_counter() - took, "docs": len(rows)})


def score(output):
    frozen = json.loads((output / "freeze.json").read_text(encoding="utf-8"))
    for path, sha in frozen["files"].items():
        if binding.digest(Path(path)) != sha:
            raise ValueError("Frozen evidence or assessment code changed")
    prediction_path = output / "predictions.jsonl"
    if binding.digest(prediction_path) != frozen["prediction_sha256"]:
        raise ValueError("Predictions changed")
    traces = binding.read_rows(prediction_path)
    gold = source_truth()
    rows = []
    for row in traces:
        reference = gold[row["id"]]
        arms = {}
        for name, method in row["arms"].items():
            exact = reader._strict_result(method["prediction"], row["case"], reference)
            arms[name] = exact | {"cost": method["cost"]}
        rows.append({"id": row["id"], "source_partition": row["source_partition"], "stratum": reference["stratum"],
                     "arms": arms, "stress": {key: value for key, value in row["stress"].items() if key != "renamed_prediction"}})
    summaries = {}
    arms = list(rows[0]["arms"])
    groups = ("all", "development", "locked", "missing_header", "repeated_header")
    for key in groups:
        group = [r for r in rows if key in ("all", r["source_partition"], r["stratum"])]
        if not group:
            continue
        baseline = [r["arms"]["baseline"]["strict_pair"] for r in group]
        counts = {arm: dict(Counter({
            "strict": sum(r["arms"][arm]["strict_pair"] for r in group),
            "title_hits": sum(sum(r["arms"][arm]["heading_source_hits"]) for r in group),
            "both_numeric_sources": sum(all(r["arms"][arm]["value_source_hits"]) for r in group),
            **{metric: sum(r["arms"][arm]["cost"][metric] for r in group) for metric in ("regions", "words", "area_pt2")},
        })) | study.paired([r["arms"][arm]["strict_pair"] for r in group], baseline) for arm in arms}
        summaries[key] = {"n": len(group), "arms": counts,
                          "stress": {key: sum(r["stress"][key] for r in group) for key in group[0]["stress"]}}
    binding.write_rows(output / "scores.jsonl", rows)
    binding.write_json(output / "summary.json", summaries)
    print(json.dumps({group: {arm: val["strict"] for arm, val in data["arms"].items()}
                      for group, data in summaries.items()}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "score"))
    parser.add_argument("observations", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.stage == "predict":
        run(args.observations, args.output)
    else:
        score(args.output)


if __name__ == "__main__":
    main()
