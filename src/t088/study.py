"""Run fixed header-read policies on public T087-format inputs; score afterward."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
from time import perf_counter

import pymupdf

from src.t087 import binding, evidence
from src.t088 import reader, route


OPTIONS = ("baseline", "same_clip_multiline", "top_pad", "structural_route", "top_pad_multiline",
           "route_multiline")
TOP_PAD = 28


def read_inputs(folder):
    cases = binding.keyed(binding.read_rows(folder / "evidence.jsonl"))
    views = binding.keyed(binding.read_rows(folder / "header_views.jsonl"))
    if cases.keys() != views.keys():
        raise ValueError("Evidence and header views have different document IDs")
    return [case | {"header_views": views[key]["views"]} for key, case in cases.items()]


def padding_probes(document, case):
    for view in binding._header_views(case):
        box = pymupdf.Rect(view["read_bbox"])
        part = pymupdf.Rect(view["part_bbox"])
        page = document[view["page"] - 1]
        box.y0 = max(page.rect.y0, min(box.y0, part.y0) - TOP_PAD)
        if view["page"] == case["row"]["page"]:
            box.y1 = min(box.y1, case["row"]["bbox"][1] - .25)
        if not box.is_empty:
            yield {key: value for key, value in view.items() if key not in ("rows", "words", "included_words", "seconds")} | {
                "id": f"{view['id']}-pad", "bbox": list(box), "read_bbox": list(box), "parent_view_id": view["id"],
            }


def route_probes(document, case):
    for slot, reason in route.choose_slots(case):
        probe = route.make_probe(document, case, slot, reason)
        if probe is not None:
            yield probe | {"read_bbox": probe["bbox"]}


def acquisition(document, proposals, roles, *, multiline):
    if multiline:
        return [reader.read_spans(document, proposal, roles) for proposal in proposals]
    return [evidence.read_header(document, proposal) for proposal in proposals]


def summarize_cost(views):
    return {"regions": len(views), "words": sum(view["words"] for view in views),
            "area_pt2": sum(pymupdf.Rect(v["read_bbox"]).get_area() for v in views)}


def choose(case, views):
    regular = binding.select(case, header_views=views)
    swapped = binding.select(case, header_views=views, roles=case["roles"][::-1])
    if regular["candidate_ids"] != swapped["candidate_ids"][::-1]:
        raise ValueError(f"Disagreement under role-order swap for {case['id']}")
    if regular["edges"] != swapped["edges"][::-1]:
        raise ValueError(f"Unstable physical title source under role-order swap for {case['id']}")
    return regular


def predict(case, arms):
    original = binding._header_views(case)
    base = choose(case, original)
    outcomes = {arm: base for arm in arms}
    extra = {arm: [] for arm in arms if arm != "baseline"}
    initial_cost = summarize_cost(original)
    if case.get("row") and not all(base["candidate_ids"]):
        with pymupdf.open(case["pdf"]) as document:
            same = None
            for arm in extra:
                if arm == "same_clip_multiline":
                    same = reader.augment(case, document)
                    outcomes[arm] = choose(case, original + same)
                    continue
                multiline = arm.endswith("_multiline")
                proposals = padding_probes(document, case) if arm.startswith("top_pad") else route_probes(document, case)
                observed = acquisition(document, proposals, case["roles"], multiline=multiline)
                for view in observed:
                    if view["page"] != case["row"]["page"]:
                        continue
                    intersect = pymupdf.Rect(view["read_bbox"]) & pymupdf.Rect(case["row"]["bbox"])
                    if intersect.get_area() > 0:
                        raise ValueError(f"A paid title region overlaps the target values in {case['id']}")
                outcomes[arm] = choose(case, original + observed)
                extra[arm] = observed
            if same is not None:
                # Cost is the footprint of the existing observation. Its raw
                # native words are revisited during replay, with no new PDF area.
                return build_record(case, initial_cost, outcomes, extra, same)
    return build_record(case, initial_cost, outcomes, extra, [])


def build_record(case, initial_cost, outcomes, extra, same_clip):
    return {"id": case["id"], "case": {key: case.get(key) for key in ("id", "row", "target_part")},
            "initial_cost": initial_cost, "arms": outcomes,
            "supplemental": {key: {"cost": summarize_cost(views), "views": views} for key, views in extra.items()},
            "same_clip_spans": same_clip}


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    files = [args.input / name for name in ("evidence.jsonl", "header_views.jsonl")]
    files += [Path(__file__), Path(reader.__file__), Path(route.__file__), Path(binding.__file__), Path(evidence.__file__)]
    frozen_inputs = {str(file): binding.digest(file) for file in files}
    cases = read_inputs(args.input)
    started = perf_counter()
    predictions = args.output / "predictions.jsonl"
    with predictions.open("x", encoding="utf-8") as stream:
        for case in cases:
            if evidence.sha(case["pdf"]) != case["pdf_sha256"]:
                raise ValueError(f"Source changed for {case['id']}")
            row = predict(case, args.arms)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    binding.write_json(args.output / "freeze.json", {
        "arms": args.arms, "files": frozen_inputs, "predictions_sha256": binding.digest(predictions),
        "n": len(cases), "wall_seconds": perf_counter() - started,
        "only_if_incomplete": True, "top_padding_points": TOP_PAD,
    })


def evaluate(record, gold):
    case = record["case"]
    answers = {}
    for arm, result in record["arms"].items():
        answers[arm] = reader._strict_result(result, case, gold)
    return {"id": record["id"], "stratum": gold["stratum"],
            "numeric_pair_in_pool": all(binding.oracle_in_pool(case, gold["expected"])),
            "arms": answers, "initial_cost": record["initial_cost"],
            "extra_cost": {arm: extra["cost"] for arm, extra in record["supplemental"].items()}}


def paired_interval(deltas):
    generator = random.Random(8802)
    draws = sorted(sum(generator.choices(deltas, k=len(deltas))) * 100 / len(deltas) for _ in range(10000))
    return [draws[249], draws[9749]]


def summarize(rows, arms):
    summary = {}
    for arm in arms:
        totals = Counter()
        differences = []
        wins, losses = [], []
        for row in rows:
            outcome = row["arms"][arm]
            success = outcome["strict_pair"]
            diff = int(success) - int(row["arms"]["baseline"]["strict_pair"])
            differences.append(diff)
            if diff > 0:
                wins.append(row["id"])
            elif diff < 0:
                losses.append(row["id"])
            totals.update({
                "strict_pairs": int(success), "two_title_sources": int(all(outcome["heading_source_hits"])),
                "title_sources": sum(outcome["heading_source_hits"]),
                "two_value_sources": int(all(outcome["value_source_hits"])),
                "missing_strict_pairs": int(success and row["stratum"] == "missing_header"),
                "repeated_strict_pairs": int(success and row["stratum"] == "repeated_header"),
            })
            totals.update(row["extra_cost"].get(arm, {}))
        summary[arm] = dict(totals) | {"wins": wins, "losses": losses, "paired_ci95_pp": paired_interval(differences)}
    return summary


def score(args):
    freeze = json.loads((args.output / "freeze.json").read_text(encoding="utf-8"))
    predictions = args.output / "predictions.jsonl"
    if binding.digest(predictions) != freeze["predictions_sha256"]:
        raise ValueError("Predictions changed")
    if any(binding.digest(Path(path)) != sha for path, sha in freeze["files"].items()):
        raise ValueError("Methods or original material changed since prediction")
    labels = binding.keyed(binding.read_rows(args.reference))
    records = binding.keyed(binding.read_rows(predictions))
    if labels.keys() != records.keys():
        raise ValueError("Reference and predictions disagree on document identity")
    rows = [evaluate(row, labels[key]) for key, row in records.items()]
    totals = summarize(rows, freeze["arms"])
    baseline = totals["baseline"]["strict_pairs"]
    best = min(totals, key=lambda arm: (-totals[arm]["strict_pairs"], len(totals[arm]["losses"]),
                                        totals[arm].get("words", 0), arm))
    summary = {"n": len(rows), "strata": Counter(row["stratum"] for row in rows),
               "reference_sha256": binding.digest(args.reference), "numeric_pool_upper": sum(row["numeric_pair_in_pool"] for row in rows),
               "initial_cost_totals": {key: sum(row["initial_cost"][key] for row in rows)
                                       for key in rows[0]["initial_cost"]},
               "arms": totals, "best": best, "strict_gain": totals[best]["strict_pairs"] - baseline}
    binding.write_rows(args.output / "scores.jsonl", rows)
    binding.write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "score"))
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arms", nargs="+", choices=OPTIONS, default=OPTIONS)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.stage == "score":
        if args.reference is None:
            parser.error("score requires --reference")
        score(args)
    else:
        if "baseline" not in args.arms:
            parser.error("include baseline in every run")
        run(args)


if __name__ == "__main__":
    main()
