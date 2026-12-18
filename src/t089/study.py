"""Compare target-row policies while holding the T088 header reader fixed."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import pymupdf
import torch

from src.t087 import binding, evidence
from src.t088 import study as header
from src.t088 import reader
from src.t089 import anchor, cells, focused


ARMS = ("baseline", "focused_detector", "native_caption", "native_column_profile")
HEADER_ARM = "top_pad_multiline"


def title_signal(document, case, hypothesis):
    slot, row, _ = hypothesis
    number = case["table"].split()[-1].casefold()
    if slot.get("caption_number") is not None:
        return 2 if slot["caption_number"] == number else -2
    observed = anchor._named_captions(document[row["page"] - 1])
    return anchor._caption_for_anchor(observed, row["bbox"], number)[0]


def choose_focused(case, document, alternatives, original):
    if original:
        alternatives = [*alternatives, original]
    if not alternatives:
        return None
    return min(alternatives, key=lambda item: (
        -title_signal(document, case, item),
        item != original,
        -item[0]["score"], item[1]["page"], item[1]["bbox"][1],
    ))


def legacy_choice(case):
    if case["row"]:
        return case["target_part"], case["row"], "legacy_located_row"
    return None


def summary_cost(result):
    return {"initial": result["initial_cost"],
            "additional": result["supplemental"][HEADER_ARM]["cost"]}


class HeaderPolicy:
    """The study's existing +28 pt multiline reader over a chosen row."""
    def __init__(self, structure):
        self.structure = structure

    def part_candidates(self, case, target):
        output = [slot for slot in case["common"]["detected_slots"]
                  if slot["classification"] == "table"
                  and (slot["table_match"] or abs(slot["page"] - target["page"]) <= 3)
                  and (slot["caption_number"] is None or slot["table_match"])
                  and slot["id"] != target["id"]]
        return sorted(output, key=lambda slot: evidence.earlier_rank(slot, target))[:evidence.MAX_PROBES]

    def reseed(self, case, document, choice):
        started = perf_counter()
        frame, row, reason = choice
        target = {"relation_basis": reason} | frame
        candidates = [evidence.plan_probe(document[slot["page"] - 1], slot, target, row,
                                           case["roles"], self.structure)
                      for slot in [target, *self.part_candidates(case, target)]]
        initial = [evidence.read_header(document, probe) for probe in candidates]
        revised = case | {"row": row, "target_part": target, "status": "ready",
                          "header_views": initial, "local": initial[0]}
        metrics = {"preview_pixels": sum(probe["preview_pixels"] for probe in candidates),
                   "frame_seconds": perf_counter() - started}
        return revised, metrics

    def decide(self, case):
        result = header.predict(case, ("baseline", HEADER_ARM))
        return {"case": result["case"], "prediction": result["arms"][HEADER_ARM],
                "header_cost": summary_cost(result)}


def frame_summary(choice):
    if choice is None:
        return None
    slot, row, reason = choice
    return {"id": slot["id"], "page": row["page"], "bbox": row["bbox"], "label_box": row["label_box"],
            "frame_bbox": slot["bbox"], "reason": reason, "word_count": row["word_count"]}


def predict(case, arms, titles, detector):
    initial = titles.decide(case)
    original = legacy_choice(case)
    sources = {arm: original for arm in arms}
    diagnostics = {"frame_attempts": [], "column_profile": {}, "anchor_alternatives": []}
    recompute = not case["row"] or len(case["common"]["row_mentions"]) > 1 or not all(
        initial["prediction"]["candidate_ids"]
    )
    if recompute and len(arms) > 1:
        with pymupdf.open(case["pdf"]) as document:
            if "focused_detector" in arms:
                alternatives, cost = focused.locate(case, document, detector)
                sources["focused_detector"] = choose_focused(case, document, alternatives, original)
                diagnostics["frame_attempts"] = cost
                diagnostics["focused_alternatives"] = [frame_summary(item) for item in alternatives]
            if any(arm.startswith("native_") for arm in arms):
                alternatives = anchor.locate(case, document)
                diagnostics["anchor_alternatives"] = [frame_summary(item) for item in alternatives]
                if "native_caption" in arms:
                    sources["native_caption"] = alternatives[0] if alternatives else original
                if "native_column_profile" in arms:
                    ranked = cells.rank(case, document, alternatives, audit=diagnostics["column_profile"])
                    sources["native_column_profile"] = ranked[0] if ranked else original

    results, cache = {}, {}
    for arm, choice in sources.items():
        if choice is None or (choice[0] == case.get("target_part") and choice[1] == case.get("row")):
            results[arm] = initial | {"selected_row": frame_summary(choice), "reseed": {}}
            continue
        key = json.dumps(choice[:2], sort_keys=True)
        if key not in cache:
            with pymupdf.open(case["pdf"]) as document:
                revised, preparation = titles.reseed(case, document, choice)
            cache[key] = (titles.decide(revised), preparation)
        decision, preparation = cache[key]
        results[arm] = decision | {"selected_row": frame_summary(choice), "reseed": preparation}
    return {"id": case["id"], "arms": results, "front_end": diagnostics}


def run(case_dir, output, arms, threads):
    output.mkdir(parents=True, exist_ok=True)
    dependency_paths = [case_dir / "evidence.jsonl", case_dir / "header_views.jsonl"]
    dependency_paths += [Path(module.__file__) for module in (anchor, cells, focused, header, reader, binding, evidence)]
    dependency_paths.append(Path(__file__))
    frozen_inputs = {str(path): binding.digest(path) for path in dependency_paths}
    cases = header.read_inputs(case_dir)
    started = perf_counter()
    torch.set_num_threads(threads)
    titles = HeaderPolicy(evidence.load_model(evidence.STRUCTURE))
    detector = evidence.load_model(evidence.DETECT, evidence.WEIGHTS_SHA256) if "focused_detector" in arms else None
    destination = output / "predictions.jsonl"
    confirmed = set()
    with torch.inference_mode(), destination.open("x", encoding="utf-8") as stream:
        for index, case in enumerate(cases, 1):
            if evidence.sha(case["pdf"]) != case["pdf_sha256"]:
                raise ValueError(f"Source fingerprint changed for {case['id']}")
            row = predict(case, arms, titles, detector)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            confirmed.add(case["id"])
            if index == len(cases) or index % 5 == 0:
                print(f"{index}/{len(cases)} cases", flush=True)
    binding.write_json(output / "freeze.json", {
        "arms": arms, "inputs": frozen_inputs, "predictions_sha256": binding.digest(destination),
        "n": len(confirmed), "wall_seconds": perf_counter() - started, "threads": threads,
        "assets": {"detector_weights": evidence.WEIGHTS_SHA256,
                   "structure_weights": evidence.sha(evidence.STRUCTURE / "model.safetensors")},
        "fixed_header_arm": HEADER_ARM, "new_answer_model_calls": 0,
    })


def paired(value, baseline):
    differences = [int(c) - int(b) for c, b in zip(value, baseline, strict=True)]
    return {"wins": differences.count(1), "losses": differences.count(-1),
            "delta_pp": sum(differences) / len(differences) * 100,
            "paired_ci95_pp": header.paired_interval(differences)}


def summarize(rows, arms):
    tallies = {}
    for arm in arms:
        counts = Counter()
        for record in rows:
            outcome = record["arms"][arm]
            pass_pair = outcome["strict_pair"]
            counts.update({"numeric_pair": int(outcome["numeric_pair"]), "strict_pair": int(pass_pair),
                           "title_hits": sum(outcome["heading_source_hits"]),
                           "missing_strict_pair": int(pass_pair and record["stratum"] == "missing_header"),
                           "repeated_strict_pair": int(pass_pair and record["stratum"] == "repeated_header"),
                           "target_row_page_hit": int(outcome["target_row_page_hit"])})
            for name in ("initial", "additional"):
                counts.update({f"title_{name}_{key}": value for key, value in outcome["header_cost"][name].items()})
            counts.update({"new_frame_header_preview_pixels": outcome["reseed"].get("preview_pixels", 0)})
        tallies[arm] = dict(counts) | {
            "strict_comparison": paired([r["arms"][arm]["strict_pair"] for r in rows],
                                        [r["arms"]["baseline"]["strict_pair"] for r in rows]),
            "numeric_comparison": paired([r["arms"][arm]["numeric_pair"] for r in rows],
                                         [r["arms"]["baseline"]["numeric_pair"] for r in rows]),
        }
    return tallies


def metrics(record, reference):
    combined = {}
    for arm, decision in record["arms"].items():
        case = decision["case"]
        measures = reader._strict_result(decision["prediction"], case, reference)
        combined[arm] = measures | {
            "numeric_pair": all(binding.oracle_in_pool(case, reference["expected"])),
            "target_row_page_hit": bool(case["row"] and case["row"]["page"] == reference["row"]["page"]),
            "selected_row": decision["selected_row"], "header_cost": decision["header_cost"],
            "reseed": decision["reseed"],
        }
    return {"id": record["id"], "stratum": reference["stratum"], "arms": combined}


def score(output, reference):
    frozen = json.loads((output / "freeze.json").read_text(encoding="utf-8"))
    if any(binding.digest(Path(path)) != sha for path, sha in frozen["inputs"].items()):
        raise ValueError("Method or input changed since prediction")
    predictions = output / "predictions.jsonl"
    if binding.digest(predictions) != frozen["predictions_sha256"]:
        raise ValueError("Frozen predictions changed")
    frozen_results = binding.keyed(binding.read_rows(predictions))
    label = binding.keyed(binding.read_rows(reference))
    if label.keys() != frozen_results.keys():
        raise ValueError("Serial inputs and reference document IDs disagree")
    results = [metrics(row, label[key]) for key, row in frozen_results.items()]
    tallies = summarize(results, frozen["arms"])
    front_end = {
        "focused_crops": sum(c["attempted"] for row in frozen_results.values()
                             for c in row["front_end"]["frame_attempts"]),
        "focused_pixels": sum(c["pixels"] for row in frozen_results.values()
                              for c in row["front_end"]["frame_attempts"]),
        "column_profile_reads": sum(len(row["front_end"]["column_profile"].get("reads", ()))
                                    for row in frozen_results.values()),
        "column_profile_words": sum(r["words"] for row in frozen_results.values()
                                    for r in row["front_end"]["column_profile"].get("reads", ())),
    }
    binding.write_json(output / "summary.json", {
        "n": len(results), "strata": Counter(r["stratum"] for r in results),
        "arms": tallies, "additional_locator_cost": front_end,
        "reference_sha256": binding.digest(reference),
    })
    binding.write_rows(output / "scores.jsonl", results)
    print(json.dumps({arm: (tally["numeric_pair"], tally["strict_pair"]) for arm, tally in tallies.items()},
                     ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "score"))
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.stage == "predict":
        if "baseline" not in args.arms:
            parser.error("baseline is required")
        run(args.input, args.output, args.arms, args.threads)
    else:
        if args.reference is None:
            parser.error("reference is required for scoring")
        score(args.output, args.reference)


if __name__ == "__main__":
    main()
