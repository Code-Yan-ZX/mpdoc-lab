"""T105 E8e: structural binding-preserving cell interface.

E8c matched predicted row labels to any cell in any row, which selected wrong cells with
high label scores. AIRA's binding-preserving merge suggests a structural constraint: the two
named rows should be labeled in the *same* label column, and the value must be read from a
different, header-matched column on each row's page.

This experiment applies that constraint to the cached POTATR grids and compares with the
unconstrained E8c interface.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
from src.t105.e8_rowcell_binding import CACHE, best_column, label_score  # noqa: E402

OUT = Path("research/results/T105")


def cells_of(per_page):
    out = []
    for page_str, data in per_page.items():
        page = int(page_str)
        for ri, cells in data["rows"].items():
            out.append((page, int(ri), cells))
    return out


def label_candidates(rows, target, threshold=0.6):
    out = []
    for page, ri, cells in rows:
        for cell in cells:
            score = label_score(target, cell["text"])
            if score >= threshold:
                for col in cell["cols"]:
                    out.append({"key": (page, ri), "label_col": int(col),
                                "score": score})
    out.sort(key=lambda x: -x["score"])
    return out[:20]


def value_at(rows, key, ci):
    for page, ri, cells in rows:
        if (page, ri) != key:
            continue
        for cell in cells:
            if ci in cell["cols"]:
                try:
                    text = str(cell["text"]).replace(",", "").replace("$", "").strip()
                    return float(text)
                except Exception:
                    return None
    return None


def main():
    predictions = json.load(open("research/results/T104/synth_rowcell_transfer.json"))
    rows_out = []
    for item in predictions:
        path = CACHE / (item["qid"] + ".json")
        if not path.exists():
            continue
        per_page = json.loads(path.read_text())
        rows = cells_of(per_page)
        pred = item.get("pred") or {}
        value = None
        detail = {}
        if pred.get("row_a") and pred.get("row_b") and pred.get("column"):
            ra = label_candidates(rows, pred["row_a"])
            rb = label_candidates(rows, pred["row_b"])
            best = None
            for cand_a in ra:
                for cand_b in rb:
                    if cand_a["key"] == cand_b["key"]:
                        continue
                    structural = 0.5 if cand_a["label_col"] == cand_b["label_col"] else 0.0
                    ca = best_column(
                        {int(p): {int(ci): v for ci, v in d["headers"].items()}
                         for p, d in per_page.items()},
                        cand_a["key"][0], pred["column"], borrowed=True)
                    cb = best_column(
                        {int(p): {int(ci): v for ci, v in d["headers"].items()}
                         for p, d in per_page.items()},
                        cand_b["key"][0], pred["column"], borrowed=True)
                    if ca is None or cb is None:
                        continue
                    if ca["ci"] == cand_a["label_col"] or cb["ci"] == cand_b["label_col"]:
                        continue
                    va = value_at(rows, cand_a["key"], ca["ci"])
                    vb = value_at(rows, cand_b["key"], cb["ci"])
                    if va is None or vb is None:
                        continue
                    score = (cand_a["score"] + cand_b["score"]
                             + ca["score"] + cb["score"] + structural)
                    if best is None or score > best[0]:
                        best = (score, va, vb, ca["ci"], cb["ci"],
                                cand_a["label_col"], cand_b["label_col"])
            if best:
                op = pred.get("op") or "diff"
                value = best[1] / best[2] if op == "ratio" and best[2] else best[1] - best[2]
                detail = {"va": best[1], "vb": best[2], "ca": best[3], "cb": best[4],
                          "label_col_a": best[5], "label_col_b": best[6],
                          "same_label_col": best[5] == best[6]}
        rows_out.append({"qid": item["qid"], "gold": item.get("gold"), "pred": pred,
                         "value": value, **detail})

    def correct(value, gold):
        try:
            return value is not None and abs(float(value) - float(
                str(gold).replace(",", ""))) <= max(1e-6, 1e-4 * abs(float(gold)))
        except Exception:
            return False

    summary = {
        "n": len(rows_out),
        "answered": sum(1 for r in rows_out if r["value"] is not None),
        "correct": sum(1 for r in rows_out if correct(r["value"], r["gold"])),
        "same_label_col": sum(1 for r in rows_out if r.get("same_label_col")),
    }
    summary["accuracy"] = round(summary["correct"] / summary["n"], 4) if summary["n"] else None
    summary["precision"] = (round(summary["correct"] / summary["answered"], 4)
                            if summary["answered"] else None)
    (OUT / "e8e_structural_interface.json").write_text(json.dumps(rows_out, indent=1))
    (OUT / "e8e_structural_interface_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()