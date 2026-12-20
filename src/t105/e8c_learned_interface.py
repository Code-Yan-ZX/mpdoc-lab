"""T105 E8c: learned role predictions through the cached natural grids.

The T104 zero-shot transfer reported 13/46 (28.3%) value accuracy, but on the 20 questions
with a clean gold operation the learned model's role selection is 13/20 exact and 15/20
tolerant (75%). This experiment takes the learned predictions and performs a
binding-preserving value lookup in the cached POTATR grids (no new parsing, no new model
call), to separate *selection* from the *grid interface*.

For each predicted (row_a, row_b, column, op):
  * find the best matching parsed row for each label (label text or any cell in the row);
  * find the best matching header on each row's page (borrow page-1 if needed);
  * extract the two values and compute.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
from src.t105.e8_rowcell_binding import (  # noqa: E402
    CACHE, best_column, build_binding, label_score,
)

OUT = Path("research/results/T105")


def find_row(labels, all_text, target):
    best = None
    for key, text in labels.items():
        score = label_score(target, text)
        if best is None or score > best[0]:
            best = (score, key)
    # Fall back to any cell text in the row (labels embedded in middle columns).
    for key, text in all_text.items():
        score = label_score(target, text)
        if best is None or score > best[0]:
            best = (score, key)
    return best if best and best[0] >= 0.5 else None


def main():
    predictions = json.load(open("research/results/T104/synth_rowcell_transfer.json"))
    rows = []
    for item in predictions:
        path = CACHE / (item["qid"] + ".json")
        if not path.exists():
            continue
        per_page = json.loads(path.read_text())
        headers, row_texts, row_all_text, row_vals = build_binding(per_page)
        pred = item.get("pred") or {}
        ra = find_row(row_texts, row_all_text, pred.get("row_a", ""))
        rb = find_row(row_texts, row_all_text, pred.get("row_b", ""))
        value = None
        detail = {}
        if ra and rb and pred.get("column"):
            ca = best_column(headers, ra[1][0], pred["column"], borrowed=True)
            cb = best_column(headers, rb[1][0], pred["column"], borrowed=True)
            if ca and cb:
                va = (row_vals.get(ra[1]) or {}).get(ca["ci"])
                vb = (row_vals.get(rb[1]) or {}).get(cb["ci"])
                if va and vb:
                    op = pred.get("op") or "diff"
                    value = (va[0] / vb[0] if op == "ratio" and vb[0] else va[0] - vb[0])
                detail = {"va": va[0] if va else None, "vb": vb[0] if vb else None,
                          "ca": ca["ci"], "cb": cb["ci"],
                          "ca_score": ca["score"], "cb_score": cb["score"]}
        rows.append({
            "qid": item["qid"], "gold": item.get("gold"),
            "pred": pred, "value": value,
            "row_a_score": round(ra[0], 3) if ra else None,
            "row_b_score": round(rb[0], 3) if rb else None,
            **detail,
        })

    def correct(value, gold):
        try:
            return value is not None and abs(float(value) - float(
                str(gold).replace(",", ""))) <= max(1e-6, 1e-4 * abs(float(gold)))
        except Exception:
            return False

    summary = {
        "n": len(rows),
        "answered": sum(1 for r in rows if r["value"] is not None),
        "correct": sum(1 for r in rows if correct(r["value"], r["gold"])),
        "empty_prediction": sum(1 for r in rows if not r["pred"]),
    }
    summary["accuracy"] = round(summary["correct"] / summary["n"], 4) if summary["n"] else None
    summary["precision"] = (round(summary["correct"] / summary["answered"], 4)
                            if summary["answered"] else None)
    (OUT / "e8c_learned_interface.json").write_text(json.dumps(rows, indent=1))
    (OUT / "e8c_learned_interface_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    for r in rows:
        if r["value"] is not None:
            print(r["qid"], r["value"], r["gold"], correct(r["value"], r["gold"]))


if __name__ == "__main__":
    main()