"""T107 R1b: score dev rows with the trained CE retriever and save top-K cells.

Used (a) to report dev containment metrics and (b) as retriever hints for the program
compiler. Run (GPU 3): python -m src.t107.r1_score_dev
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, ".")

from src.t107.s1_binding_benchmark import cell_universe, ordered, tables_for  # noqa: E402
from src.t107.retriever_train import (  # noqa: E402
    CKPT, MAX_LEN, load_rows, score_cells, top_set_from_cells, column_joint_top_set,
)

T107 = Path("research/results/T107")


def main():
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    rows = load_rows()
    split = json.load(open(T107 / "split.json"))
    dev = set(split["dev_docs"])
    tok = AutoTokenizer.from_pretrained(CKPT)
    model = AutoModelForSequenceClassification.from_pretrained(CKPT)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    out_rows, topcells = [], {}
    for idx, row in enumerate(rows):
        if row["doc"] not in dev:
            continue
        cells = cell_universe(tables_for(row["doc"]))
        scores = score_cells(model, tok, row["question"], cells, device)
        for cell, score in zip(cells, scores):
            cell["score"] = round(score, 6)
        gold = set(map(tuple, row["gold"]))
        order = ordered(cells)
        rank_map = {}
        for i, c in enumerate(order, 1):
            k = (c["t"], c["r"], c["c"])
            if k in gold and k not in rank_map:
                rank_map[k] = i
        ranks = sorted(rank_map.get(g, 10 ** 9) for g in gold)
        n = len(gold)
        out_rows.append({
            "qid": row["qid"], "doc": row["doc"], "case_name": row["case_name"],
            "contain": {str(k): int(ranks[-1] <= k) for k in (1, 3, 5, 10, 20, 50)},
            "independent_exact": top_set_from_cells(cells, n) == gold,
            "column_joint_exact": column_joint_top_set(cells, n) == gold,
        })
        topcells[row["qid"]] = [
            {"t": c["t"], "r": c["r"], "c": c["c"], "score": c["score"],
             "row_key": c["row_key"][:120], "col_key": c["col_key"][:90],
             "raw": c["raw"][:60]}
            for c in order[:20]
        ]
        if (idx + 1) % 50 == 0:
            print("scored", idx + 1, flush=True)
    with (T107 / "r1_dev_eval_rows.jsonl").open("w") as fh:
        for r in out_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(topcells, open(T107 / "r1_dev_topcells.json", "w"))
    summary = {
        "n": len(out_rows),
        "containment": {k: sum(r["contain"][str(k)] for r in out_rows)
                        for k in (1, 3, 5, 10, 20, 50)},
        "independent_exact": sum(r["independent_exact"] for r in out_rows),
        "column_joint_exact": sum(r["column_joint_exact"] for r in out_rows),
    }
    (T107 / "r1_dev_eval_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()