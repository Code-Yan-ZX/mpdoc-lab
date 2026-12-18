"""Run the T090 PyMuPDF table-finder baseline on the fresh T093 cohort."""

import argparse
from collections import Counter
import json
from pathlib import Path

from src.t087 import binding
from src.t088 import reader
from src.t090 import pymupdf_baseline
from src.t091 import common

OUT = Path("research/results/T093_fresh")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    observations = common.read_rows(args.out / "observations.jsonl")
    references = common.keyed(common.read_rows(args.out / "cohort_reference.jsonl"))
    rows = []
    for observation in observations:
        reference = references[observation["id"]]
        prediction = pymupdf_baseline.predict_document(observation)
        scores = {}
        for arm, record in prediction["arms"].items():
            case = record["case"]
            decision = record["decision"]
            key = "native_same_window" if arm == "native_same_window" else f"pymupdf_{arm}"
            scores[key] = reader._strict_result(decision, case, reference)
            scores[key]["case_id"] = case.get("id")
        rows.append({"id": observation["id"], "stratum": reference["stratum"], "arms": scores,
                     "pages": prediction["pages"]})
    common.write_rows(args.out / "pymupdf_baseline_scores.jsonl", rows)
    summary = {"n": len(rows), "arms": {}}
    for arm in ("native_same_window", "pymupdf_lines", "pymupdf_text"):
        summary["arms"][arm] = {
            "strict": sum(row["arms"][arm]["strict_pair"] for row in rows),
            "value": sum(all(row["arms"][arm]["value_source_hits"]) for row in rows),
            "heading": sum(all(row["arms"][arm]["heading_source_hits"]) for row in rows),
        }
    summary["by_stratum"] = {}
    for stratum in ("missing_header", "repeated_header"):
        subset = [row for row in rows if row["stratum"] == stratum]
        summary["by_stratum"][stratum] = {
            "n": len(subset),
            **{arm: sum(row["arms"][arm]["strict_pair"] for row in subset) for arm in summary["arms"]},
        }
    common.write_json(args.out / "pymupdf_baseline_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()