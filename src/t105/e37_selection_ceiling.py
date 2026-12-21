"""T105 E37: end-to-end ceiling of content-free necessary-evidence selection.

E34 reports a per-cell AUC of .887 on natural support/control cells. That number does not
say whether a *decision* built on the predictor is better than reading the evidence. This
experiment closes that gap on the 46 natural row-cell questions:

  1. score every annotated candidate cell with the E34 content-free model;
  2. take the top-k cells and check whether the two support cells are recovered;
  3. give the selected cells a **perfect reader** (their annotated values) and execute the
     operation. This is an upper bound on any reader: selection error cannot be repaired
     downstream.
  4. compare with the full-page reader (E21: 18/46) and the best oracle selection inside
     the same candidate pool.

If selection+perfect reader is below the full-page reader, the learned necessity layer is
not decision value: the reader's own grounding dominates, and "necessary evidence is
learnable" does not imply "the acquisition decision is identifiable".

Outputs: research/results/T105/e37_selection_ceiling.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
from src.t105.common import parse_number  # noqa: E402
from src.t105.e34_necessary_cells import (  # noqa: E402
    build_synthetic, features, overlap, predict,
)

ROOT = Path("research/results/T104")
OUT = Path("research/results/T105")
ANN = "/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/metadata/annotations.jsonl"


def match(a, b):
    a, b = str(a or ""), str(b or "")
    return overlap(a, b) >= 0.6 or a.lower() == b.lower()


def execute(op, a, b):
    if a is None or b is None:
        return None
    if op == "diff":
        return a - b
    if op == "ratio":
        return a / b if b else None
    if op == "compare":
        return "tie" if a == b else ("a" if a > b else "b")
    return None


def correct(value, gold):
    try:
        if value is None:
            return False
        if isinstance(value, str):
            return str(gold).strip().lower() == value
        return abs(float(value) - float(str(gold).replace(",", ""))) <= max(
            1e-6, 1e-4 * abs(float(gold)))
    except Exception:
        return False


def main():
    gold = json.load(open(ROOT / "pubtables_gold_cell.json"))
    annotations = {}
    for line in open(ANN):
        row = json.loads(line)
        annotations[row["qid"]] = row["annotation"].get("cell_values") or []
    model, synthetic = build_synthetic()
    rows = []
    for item in gold:
        plan = item.get("plan") or {}
        row_a, row_b, column = plan.get("row_a"), plan.get("row_b"), plan.get("column")
        op = plan.get("op") or ("diff" if "diff" in item["qid"] else
                               "ratio" if "ratio" in item["qid"] else None)
        if not (row_a and row_b and column) or op not in ("diff", "ratio", "compare"):
            continue
        cells = []
        for cell in annotations.get(item["qid"], []):
            if not (cell.get("row_label") and cell.get("column_header")):
                continue
            cells.append({**cell, "num": parse_number(cell.get("value"))})
        if len(cells) < 2:
            continue
        labels = sorted({str(c["row_label"]) for c in cells})
        columns = sorted({str(c["column_header"]) for c in cells})
        for cell in cells:
            cell["p"] = float(predict(model, [features(
                item["question"], str(cell["row_label"]),
                str(cell["column_header"]), labels, columns)])[0])
            cell["role"] = ("a" if match(cell["row_label"], row_a) else
                            "b" if match(cell["row_label"], row_b) else None)
            cell["col_ok"] = match(cell["column_header"], column)
        ranked = sorted(cells, key=lambda c: -c["p"])
        top = ranked[:2]
        roles = sorted(c["role"] for c in top if c["col_ok"] and c["role"])
        exact = roles == ["a", "b"]
        value = None
        if exact and all(c["num"] is not None for c in top):
            a = next(c["num"] for c in top if c["role"] == "a")
            b = next(c["num"] for c in top if c["role"] == "b")
            value = execute(op, a, b)
        oracle_value = None
        ca = [c for c in cells if c["col_ok"] and c["role"] == "a" and c["num"] is not None]
        cb = [c for c in cells if c["col_ok"] and c["role"] == "b" and c["num"] is not None]
        if ca and cb:
            a = max(ca, key=lambda c: c["p"])["num"]
            b = max(cb, key=lambda c: c["p"])["num"]
            oracle_value = execute(op, a, b)
        positives = [i for i, c in enumerate(ranked) if c["role"] and c["col_ok"]]
        rows.append({
            "qid": item["qid"], "op": op, "pool": len(cells),
            "n_support": len(positives),
            "top1_support": bool(ranked[0]["role"] and ranked[0]["col_ok"]),
            "top2_both": exact,
            "top2_positive": sum(1 for c in top if c["role"] and c["col_ok"]),
            "first_rank": positives[0] if positives else None,
            "selected_exact": exact,
            "selected_value": value,
            "selected_correct": correct(value, item["answer"]),
            "oracle_value": oracle_value,
            "oracle_correct": correct(oracle_value, item["answer"]),
            "gold": item["answer"],
        })
    n = len(rows)
    summary = {
        "n_questions": n,
        "questions_with_both_support": sum(1 for r in rows if r["n_support"] >= 2),
        "top1_support_rate": round(sum(r["top1_support"] for r in rows) / n, 4),
        "top2_both_rate": round(sum(r["top2_both"] for r in rows) / n, 4),
        "top2_both_given_both_in_pool": round(
            sum(r["top2_both"] for r in rows) /
            max(1, sum(1 for r in rows if r["n_support"] >= 2)), 4),
        "top2_positive_rate": round(sum(r["top2_positive"] for r in rows) / (2 * n), 4),
        "selected_reader_correct": sum(r["selected_correct"] for r in rows),
        "selected_reader_accuracy": round(
            sum(r["selected_correct"] for r in rows) / n, 4),
        "oracle_pool_correct": sum(r["oracle_correct"] for r in rows),
        "oracle_pool_accuracy": round(sum(r["oracle_correct"] for r in rows) / n, 4),
        "full_page_reference": {"correct": 18, "n": 46, "accuracy": 0.391},
    }
    (OUT / "e37_selection_ceiling.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=1) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()