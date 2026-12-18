"""Re-score T092 train predictions at IoU 0.3/0.5/0.7."""

import argparse
import json
from pathlib import Path

from src.t087 import binding
from src.t091 import common

SOURCE = Path("research/results/T092/token_repairs.jsonl")
OUT = Path("research/results/T103")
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
    rows = common.read_rows(SOURCE)
    docs = {doc["id"]: doc for doc in common.load_documents()}
    summary = {}
    for threshold in IOU:
        base = repair = wins = losses = 0
        for row in rows:
            doc = docs[row["id"]]
            base_case = strict(doc["case"], doc["reference"], row["base"]["prediction"], threshold)
            repair_case = strict(doc["case"], doc["reference"], row["repaired"]["prediction"], threshold)
            base += base_case
            repair += repair_case
            wins += repair_case and not base_case
            losses += base_case and not repair_case
        summary[str(threshold)] = {"base": base, "repair": repair, "wins": wins, "losses": losses}
    common.write_json(args.out / "iou_sensitivity.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()