"""Fresh 112 IoU sensitivity for full evidence and exact coverage repair."""

import argparse
import json
from pathlib import Path

from src.t087 import binding
from src.t092 import study
from src.t093 import evaluate

OUT = Path("research/results/T103")
COHORTS = (Path("research/results/T093_fresh"), Path("research/results/T094_val"))
IOU = (0.3, 0.5, 0.7)


def strict(case, reference, prediction, threshold):
    cells = binding._numeric_cells(case)
    for index, cell_id in enumerate(prediction["candidate_ids"]):
        cell = cells.get(cell_id)
        edge = prediction["edges"][index]
        if cell is None or edge is None:
            return False
        if not binding.exact_value(cell["value"], reference["expected"][index]["value"]):
            return False
        expected = reference["expected"][index]
        if not (case["row"]["page"] == expected["page"]
                and binding.iou(cell["box"], expected["box"]) >= threshold):
            return False
        headings = [heading for heading in (reference["source_headers"][index],
                                            reference["target_headers"][index]) if heading]
        if not any(edge["header_page"] == heading["page"]
                   and binding.iou(edge["header_box"], heading["box"]) >= threshold
                   for heading in headings):
            return False
    return True


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    docs = [doc for cohort in COHORTS for doc in evaluate.load_documents(cohort)]
    from src.t091 import common
    predictions = {}
    for doc in docs:
        baseline_prediction = common.select(doc, doc["parts"])
        repaired = study.repair(doc)
        predictions[doc["id"]] = (doc, baseline_prediction, repaired)
    summary = {}
    for threshold in IOU:
        base = repair = wins = losses = 0
        for doc, baseline_prediction, repaired in predictions.values():
            base_case = strict(doc["case"], doc["reference"], baseline_prediction, threshold)
            repair_case = strict(doc["case"], doc["reference"],
                                 repaired["repaired"]["prediction"], threshold)
            base += base_case
            repair += repair_case
            wins += repair_case and not base_case
            losses += base_case and not repair_case
        summary[str(threshold)] = {"base": base, "repair": repair, "wins": wins, "losses": losses}
    common.write_json(args.out / "fresh_iou_sensitivity.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()