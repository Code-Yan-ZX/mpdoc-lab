"""T105 E8d: learned role predictions on the gold annotation cells.

E8c showed the learned predictions still fail when resolved against the noisy POTATR grid.
This experiment uses the gold per-question `cell_values` annotation as the interface: given
the model's predicted (row_a, row_b, column, op), find the matching cells and compute. It
isolates whether the learned role selection is the bottleneck or the grid/parser interface.

Both orientations are tried: direct (row_label=entity, column_header=attribute) and
transposed (swapped), because some tables put entities in columns.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, ".")

OUT = Path("research/results/T105")
ANN = Path("/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/metadata/annotations.jsonl")


def norm(text):
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def match(a, b):
    a, b = norm(a), norm(b)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if a in b or b in a:
        return 0.8
    ta, tb = set(a.split()), set(b.split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def cell_value(cells, entity, attribute, transposed):
    best = (0.0, None)
    for cell in cells:
        row_label = cell.get("row_label", "")
        column = cell.get("column_header", "")
        if transposed:
            score = 0.7 * match(entity, column) + 0.3 * match(attribute, row_label)
        else:
            score = 0.7 * match(entity, row_label) + 0.3 * match(attribute, column)
        if score > best[0]:
            best = (score, cell.get("value"))
    return best[1] if best[0] >= 0.5 else None


def num(text):
    text = str(text).replace(",", "").replace("$", "").replace("%", "").strip()
    try:
        return float(text)
    except Exception:
        return None


def main():
    annotations = {}
    for line in open(ANN):
        row = json.loads(line)
        annotations[row["qid"]] = row["annotation"].get("cell_values") or []
    predictions = json.load(open("research/results/T104/synth_rowcell_transfer.json"))

    def correct(value, gold):
        try:
            return value is not None and abs(float(value) - float(
                str(gold).replace(",", ""))) <= max(1e-6, 1e-4 * abs(float(gold)))
        except Exception:
            return False

    rows = []
    for item in predictions:
        pred = item.get("pred") or {}
        cells = annotations.get(item["qid"])
        if not cells:
            continue
        value = None
        stage = None
        if pred.get("row_a") and pred.get("row_b") and pred.get("column"):
            # Try both orientations and keep the one with two numeric operands.
            for transposed in (False, True):
                va = num(cell_value(cells, pred["row_a"], pred["column"], transposed))
                vb = num(cell_value(cells, pred["row_b"], pred["column"], transposed))
                if va is not None and vb is not None:
                    op = pred.get("op") or "diff"
                    value = (va / vb if op == "ratio" and vb else va - vb)
                    stage = "transposed" if transposed else "direct"
                    break
        rows.append({"qid": item["qid"], "gold": item.get("gold"), "pred": pred,
                     "value": value, "orientation": stage,
                     "correct": int(correct(value, item.get("gold")))})

    summary = {
        "n": len(rows),
        "answered": sum(1 for r in rows if r["value"] is not None),
        "correct": sum(r["correct"] for r in rows),
        "direct": sum(1 for r in rows if r["orientation"] == "direct"),
        "transposed": sum(1 for r in rows if r["orientation"] == "transposed"),
    }
    summary["accuracy"] = round(summary["correct"] / summary["n"], 4) if summary["n"] else None
    summary["precision"] = (round(summary["correct"] / summary["answered"], 4)
                            if summary["answered"] else None)
    (OUT / "e8d_gold_interface.json").write_text(json.dumps(rows, indent=1))
    (OUT / "e8d_gold_interface_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    for r in rows:
        if r["correct"]:
            print("OK", r["qid"], r["value"], r["gold"], r["orientation"])


if __name__ == "__main__":
    main()