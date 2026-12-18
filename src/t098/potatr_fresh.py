"""Run the official POTATR v1.1-Pub parser on the fresh 112 cohort."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import torch

from src.t087 import binding
from src.t088 import reader
from src.t090 import potatr_baseline
from src.t091 import common

COHORTS = (Path("research/results/T093_fresh"), Path("research/results/T094_val"))
OUT = Path("research/results/T098")
CONFIG = Path("/DataDisk2/yzx/doct/artifacts/T090/potatr/vendor/configs/model/potatr_v1.json")
WEIGHTS = Path("/DataDisk2/yzx/doct/artifacts/T090/potatr/POTATR-v1.1-Pub.safetensors")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--limit", type=int, default=None)
    cli.add_argument("--threads", type=int, default=4)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    observations = []
    references = {}
    for cohort in COHORTS:
        for row in common.read_rows(cohort / "observations.jsonl"):
            if not row.get("pages") or not row["case"].get("row"):
                continue
            observations.append(row)
            references[row["id"]] = next(
                ref for ref in common.read_rows(cohort / "cohort_reference.jsonl") if ref["id"] == row["id"])
    if args.limit:
        observations = observations[:args.limit]
    torch.set_num_threads(args.threads)
    from potatr import inference
    model, model_args = inference.load_model([str(CONFIG)], str(WEIGHTS), "cpu")

    def infer(image, words):
        return inference.run_on_page(model, model_args, image, words)

    started = perf_counter()
    scores = []
    for index, observation in enumerate(observations, 1):
        result = potatr_baseline.predict_document(observation, infer)
        reference = references[result["id"]]
        score = reader._strict_result(result["decision"], result["case"], reference)
        scores.append({
            "id": result["id"], "stratum": reference["stratum"], "pages": result["pages"],
            "parsed_row_found": result["parsed_row_found"], **score,
        })
        print(index, result["id"], score["strict_pair"], flush=True)
    common.write_rows(args.out / "scores.jsonl", scores)
    summary = {
        "n": len(scores),
        "strict": sum(row["strict_pair"] for row in scores),
        "value": sum(all(row["value_source_hits"]) for row in scores),
        "heading": sum(all(row["heading_source_hits"]) for row in scores),
        "parsed_row_found": sum(row["parsed_row_found"] for row in scores),
        "by_stratum": {},
        "seconds": round(perf_counter() - started, 2),
        "config_sha256": binding.digest(CONFIG), "weights_sha256": binding.digest(WEIGHTS),
        "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
    }
    for stratum in ("missing_header", "repeated_header"):
        subset = [row for row in scores if row["stratum"] == stratum]
        summary["by_stratum"][stratum] = {
            "n": len(subset), "strict": sum(row["strict_pair"] for row in subset),
            "value": sum(all(row["value_source_hits"]) for row in subset),
        }
    common.write_json(args.out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()