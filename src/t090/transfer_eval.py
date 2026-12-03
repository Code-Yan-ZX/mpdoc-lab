"""Run the frozen row/header components on externally sourced PDF questions."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import pymupdf
import torch

from src.t087 import binding, evidence
from src.t088 import reader
from src.t089 import parallel, study
from src.t090 import assessment, followup, replay


ARMS = ("baseline", "word_spans_same_crops", "without_padding", "word_spans_plus_landmark")


def predict(public, output, *, followup_mode=False):
    cases = binding.keyed(binding.read_rows(public))
    if not cases or not all(set(case) == {"id", "pdf", "pdf_sha256", "table", "row_label", "roles"}
                            for case in cases.values()):
        raise ValueError("Expected the fixed public PDF/question schema")
    output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    parallel.initialize(4, ["baseline", "native_caption"])
    replay.MODELS.update(detector=parallel.MODELS["detector"], structure=parallel.MODELS["structure"])
    spans = assessment.interleaved_module()
    destination = output / "predictions.jsonl"
    with torch.inference_mode(), destination.open("x", encoding="utf-8") as stream:
        for case in cases.values():
            fixed = parallel.execute(case)
            observation = replay.run_case({"public": case, "previous": fixed["arms"]["native_caption"],
                                           "source_partition": "external", "threads": 4})
            if followup_mode:
                with pymupdf.open(case["pdf"]) as document:
                    case_spans, _ = (assessment.observed_spans(observation["case"], observation["views"], document, spans)
                                     if observation["case"]["row"] else ([], 0))
                result = followup.predict(observation, case_spans, spans)
                result["arms"] = {key: result["arms"][key] for key in (
                    "baseline", "interleaved", "interleaved_nearest_before_row", "interleaved_deep_on_abstention")}
            else:
                result = assessment.predict(observation, spans)
                result["arms"] = {key: result["arms"][key] for key in ARMS}
                result["numeric_pair_case"] = fixed["arms"]["native_caption"]["case"]
            evidence.append(stream, result)
    binding.write_json(output / "freeze.json", {
        "public_sha256": binding.digest(public), "raw_sha256": binding.digest(destination), "n": len(cases),
        "wall_seconds": perf_counter() - start, "arms": list(result["arms"]),
        "tested_pipeline": "frozen T089 automatic row and both title readers; replay reuses original model weights",
    })


def score(reference, output, *, followup_mode=False):
    truth = binding.keyed(binding.read_rows(reference))
    raw = output / "predictions.jsonl"
    values = binding.keyed(binding.read_rows(raw))
    if truth.keys() != values.keys():
        raise ValueError("Different transfer corpus")
    freeze = json.loads((output / "freeze.json").read_text(encoding="utf-8"))
    if freeze["raw_sha256"] != binding.digest(raw):
        raise ValueError("Transfer predictions changed")
    if followup_mode:
        rows, summary = followup.score(values.values(), truth)
        binding.write_rows(output / "scores.jsonl", rows)
        binding.write_json(output / "summary.json", summary)
        return
    rows = []
    for key, row in values.items():
        gold = truth[key]
        outcomes = {}
        for arm, item in row["arms"].items():
            tested = reader._strict_result(item["prediction"], row["case"], gold)
            outcomes[arm] = tested | {"cost": item["cost"]}
        rows.append({"id": key, "stratum": gold["stratum"], "arms": outcomes,
                     "numeric_pool_pair": all(binding.oracle_in_pool(row["numeric_pair_case"], gold["expected"]))})
    summary = {"n": len(rows), "strata": Counter(row["stratum"] for row in rows),
               "numeric_pool_pair": sum(row["numeric_pool_pair"] for row in rows),
               "arms": {arm: {"strict": sum(row["arms"][arm]["strict_pair"] for row in rows),
                              "physical_numeric": sum(all(row["arms"][arm]["value_source_hits"]) for row in rows),
                              "title_source_hits": sum(sum(row["arms"][arm]["heading_source_hits"]) for row in rows),
                              "words": sum(row["arms"][arm]["cost"]["words"] for row in rows),
                              **study.paired([r["arms"][arm]["strict_pair"] for r in rows],
                                             [r["arms"]["baseline"]["strict_pair"] for r in rows])}
                        for arm in ARMS}}
    binding.write_rows(output / "scores.jsonl", rows)
    binding.write_json(output / "summary.json", summary)
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "score"))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--followup", action="store_true")
    args = parser.parse_args()
    (predict if args.stage == "predict" else score)(args.source, args.output, followup_mode=args.followup)


if __name__ == "__main__":
    main()
