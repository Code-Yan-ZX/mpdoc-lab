"""T107 E1 rescore: evaluate E1 LLM predictions against the revised gold evidence set.

The E1 run stores predicted cells; gold cells in the row used the first-pass value-role
filter (numeric cells only). This script rebuilds the revised gold set (all VALUE roles,
text and numeric) from the annotations and recomputes cell-level and answer metrics.

Run: python -m src.t107.e1_rescore
"""
from __future__ import annotations

import collections
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, ".")

from src.t105.common import parse_number  # noqa: E402

T107 = Path("research/results/T107")
ANN = "/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/metadata/annotations.jsonl"
QA = "/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/data/test.jsonl"
CORPUS = "/DataDisk2/yzx/doct/artifacts/T079/corpus/pubtablesv2/Full Documents"
VALUE_ROLES = {"operand", "match", "answer", "lookup", "condition"}


def tables_for(doc):
    for split in ("test", "val"):
        path = f"{CORPUS}/{split}/tables/{doc}_tables.json"
        if os.path.exists(path):
            return json.load(open(path))
    return []


def norm(s):
    s = str(s).replace("\u2212", "-").replace("\u2013", "-").replace("\u2014", "-")
    s = s.replace(",", "").replace("$", "").replace("%", "")
    return re.sub(r"\s+", " ", s).strip().lower()


def revised_gold():
    qa = {json.loads(line)["qid"]: json.loads(line) for line in open(QA)}
    cache = {}
    out = {}
    for line in open(ANN):
        record = json.loads(line)
        qid = record["qid"]
        doc = qa[qid]["doc_id"]
        if doc not in cache:
            cache[doc] = tables_for(doc)
        tables = cache[doc]
        gold = set()
        for cell in record["annotation"].get("cell_values") or []:
            if cell.get("role") not in VALUE_ROLES:
                continue
            ti, ri, ci = cell.get("table_id"), cell.get("row_idx"), cell.get("col_idx")
            if (not isinstance(ti, int) or not (1 <= ti <= len(tables))
                    or ri is None or ci is None):
                continue
            grid = tables[ti - 1].get("grid_con") or []
            if ri >= len(grid) or ci >= len(grid[ri]):
                continue
            if norm(grid[ri][ci]) == norm(cell.get("value")):
                gold.add((ti, ri, ci))
        out[qid] = gold
    return out


def consistent(cells):
    if not cells:
        return False
    cols = {(t, c) for t, _, c in cells}
    rows = {(t, r) for t, r, _ in cells}
    return len(cols) == 1 and len(rows) == len(cells)


def classify(pred, gold):
    if pred is None:
        return "parse_error"
    pred, gold = set(pred), set(gold)
    if not pred:
        return "no_cells"
    if pred == gold:
        return "exact"
    if pred < gold:
        return "omission"
    if pred > gold:
        return "extra"
    gold_cols = {(t, c) for t, _, c in gold}
    pred_cols = {(t, c) for t, _, c in pred}
    if not (gold_cols & pred_cols):
        return "column_wrong"
    if len(gold_cols) == 1 and len(pred_cols) > 1:
        return "mixed_columns"
    if pred & gold:
        return "partial_mix"
    return "row_wrong"


def main():
    gold_map = revised_gold()
    rows = [json.loads(line) for line in open(T107 / "e1_llm_binding.jsonl")]
    out = []
    for row in rows:
        qid = row["qid"]
        if "cell_class" not in row:
            continue
        gold = gold_map.get(qid, set())
        pred = [tuple(x) for x in (row.get("pred_cells") or [])] if row.get("pred_cells") is not None else None
        intersect = len(set(pred or []) & gold)
        rec = {
            "qid": qid, "case_name": row["case_name"],
            "pred_status": row.get("status"),
            "n_gold_rev": len(gold), "n_pred": len(pred) if pred is not None else None,
            "recall": (intersect / len(gold)) if gold else None,
            "precision": (intersect / len(pred)) if pred else None,
            "exact_rev": (set(pred or []) == gold),
            "contains_gold": gold <= set(pred or []),
            "class_rev": classify(pred, gold),
            "gold_consistent": consistent(gold),
            "pred_consistent": consistent(pred or []),
            "gold_single_column": len({(t, c) for t, _, c in gold}) == 1,
            "gold_single_table": len({t for t, _, _ in gold}) == 1,
            "answer_ok": row.get("answer_ok"),
            "seconds": row.get("seconds"),
        }
        out.append(rec)
    with (T107 / "e1_rescore_rows.jsonl").open("w") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "n": len(out),
        "exact_rev": sum(r["exact_rev"] for r in out),
        "mean_recall": round(sum(r["recall"] or 0 for r in out) / max(1, len(out)), 4),
        "mean_precision": round(sum(r["precision"] or 0 for r in out) / max(1, len(out)), 4),
        "answer_ok": sum(r["answer_ok"] is True for r in out),
        "classes": dict(collections.Counter(r["class_rev"] for r in out)),
        "by_case": {},
    }
    for case, group in collections.Counter(r["case_name"] for r in out).items():
        sub = [r for r in out if r["case_name"] == case]
        summary["by_case"][case] = {
            "n": len(sub),
            "exact_rev": sum(r["exact_rev"] for r in sub),
            "mean_recall": round(sum(r["recall"] or 0 for r in sub) / len(sub), 3),
            "answer_ok": sum(r["answer_ok"] is True for r in sub),
        }
    (T107 / "e1_rescore_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()