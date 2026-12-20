"""T105 E8b: row-label column selection for natural row-cell binding.

E8 assumed the leftmost column is the row-label column. Many tables put the label in a
middle column, and some transpose entities into columns. Using the cached POTATR grids (no
new parsing), this experiment scores every column as a candidate row-label column by how
well its row texts cover the question, then re-runs the binding certificate under:

  * left column (T104/E8 baseline);
  * best label column;
  * best label column + question-driven row candidates.

It reports whether the label column is the binding bottleneck.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, ".")
from src.t105.e8_rowcell_binding import (  # noqa: E402
    CACHE, label_score, num, toks,
)

OUT = Path("research/results/T105")


def rows_of(per_page):
    out = []
    for page_str, data in per_page.items():
        page = int(page_str)
        for ri, cells in data["rows"].items():
            out.append((page, int(ri), cells))
    return out


def max_col(rows):
    cols = [c for _, _, cells in rows for cell in cells for c in cell["cols"]]
    return max(cols, default=0)


def labels_for(rows, lj):
    labels = {}
    for page, ri, cells in rows:
        text = " ".join(cell["text"] for cell in cells if lj in cell["cols"]).strip()
        if text:
            labels[(page, ri)] = text
    return labels


def score_column(labels, question):
    scores = [label_score(text, question) for text in labels.values()]
    if not scores:
        return 0.0, 0.0
    hits = sum(1 for s in scores if s >= 0.8)
    return hits / len(scores), sum(scores) / len(scores)


def best_column_for_page(per_page, page, name):
    data = per_page.get(str(page), {})
    best = None
    for ci, labels in data.get("headers", {}).items():
        score = max((label_score(lab, name) for lab in labels), default=0.0)
        if score >= 0.5 and (best is None or score > best[0]):
            best = (score, int(ci))
    return best


def evaluate(per_page, rows, labels, question, column_name, op, topk=8):
    candidates = [(key, label_score(text, question)) for key, text in labels.items()]
    candidates = [(k, s) for k, s in candidates if s >= 0.6]
    candidates.sort(key=lambda x: -x[1])
    candidates = candidates[:topk]
    answers = []
    for ka, sa in candidates:
        for kb, sb in candidates:
            if ka == kb:
                continue
            ca = best_column_for_page(per_page, ka[0], column_name)
            cb = best_column_for_page(per_page, kb[0], column_name)
            if ca is None or cb is None:
                continue
            # Value lookup: the cell in the row whose column span includes ci.
            def value(key, ci):
                page, ri, cells = next((p, r, c) for p, r, c in rows
                                       if p == key[0] and r == key[1])
                for cell in cells:
                    if ci in cell["cols"]:
                        return num(cell["text"])
                return None
            va, vb = value(ka, ca[1]), value(kb, cb[1])
            if va is None or vb is None:
                continue
            v = (va / vb if op == "ratio" and vb else va - vb)
            answers.append({"value": v, "score": sa + sb + ca[0] + cb[0],
                            "row_a": list(ka), "row_b": list(kb),
                            "col_a": ca[1], "col_b": cb[1]})
    gold_in = 0
    top1 = None
    if answers:
        best = max(a["score"] for a in answers)
        top = [a for a in answers if a["score"] == best]
        if len({round(a["value"], 9) for a in top}) == 1:
            top1 = top[0]["value"]
    return {"answers": len(answers), "unique": len({round(a["value"], 9) for a in answers}),
            "top1": top1, "answers_list": answers[:20]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    questions = json.load(open("research/results/T104/pubtables_cell_full.json"))
    if args.limit:
        questions = questions[: args.limit]

    def correct(value, gold):
        try:
            return value is not None and abs(float(value) - float(
                str(gold).replace(",", ""))) <= max(1e-6, 1e-4 * abs(float(gold)))
        except Exception:
            return False

    out = []
    for q in questions:
        path = CACHE / (q["qid"] + ".json")
        if not path.exists():
            continue
        per_page = json.loads(path.read_text())
        rows = rows_of(per_page)
        if not rows:
            continue
        ncol = max_col(rows)
        scores = []
        for lj in range(ncol + 1):
            labels = labels_for(rows, lj)
            cov, mean = score_column(labels, q["question"])
            scores.append((cov, mean, lj, labels))
        scores.sort(reverse=True)
        best_cov, best_mean, best_lj, best_labels = scores[0]
        left_labels = labels_for(rows, 0)
        column_name = (q.get("schema") or {}).get("column_name", "")
        op = (q.get("schema") or {}).get("op") or "diff"
        left = evaluate(per_page, rows, left_labels, q["question"], column_name, op)
        best = evaluate(per_page, rows, best_labels, q["question"], column_name, op)
        out.append({
            "qid": q["qid"], "answer": q["answer"], "best_lj": best_lj,
            "best_cov": round(best_cov, 4), "best_mean": round(best_mean, 4),
            "left_lj": 0, "n_cols": ncol + 1,
            "left_correct_top1": int(correct(left["top1"], q["answer"])),
            "best_correct_top1": int(correct(best["top1"], q["answer"])),
            "left_gold_in": int(any(correct(a["value"], q["answer"])
                                    for a in left["answers_list"])),
            "best_gold_in": int(any(correct(a["value"], q["answer"])
                                    for a in best["answers_list"])),
            "left_answers": left["answers"], "best_answers": best["answers"],
        })
    summary = {
        "n": len(out),
        "best_lj_changed": sum(1 for r in out if r["best_lj"] != 0),
        "left_top1_correct": sum(r["left_correct_top1"] for r in out),
        "best_top1_correct": sum(r["best_correct_top1"] for r in out),
        "left_gold_in": sum(r["left_gold_in"] for r in out),
        "best_gold_in": sum(r["best_gold_in"] for r in out),
    }
    (OUT / "e8b_label_column.json").write_text(json.dumps(out, indent=1))
    (OUT / "e8b_label_column_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()