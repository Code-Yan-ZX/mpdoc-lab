"""T107 R2: end-to-end table retrieval with the learned cell retriever (held-out docs).

For each held-out question, score every cell of every table in the document with (a) the
trained cross-encoder and (b) BM25, aggregate to table scores (max cell score / mean top-3),
and measure whether the question's gold table(s) are retrieved at top-1/top-3. This tests
whether the learned retriever can replace the gold-table interface in the end-to-end
pipeline.

Run (GPU 3): python -m src.t107.r2_table_retrieval
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, ".")

from src.t107.s1_binding_benchmark import (  # noqa: E402
    bm25_scores, cell_universe, tables_for,
)
from src.t107.retriever_train import CKPT, score_cells  # noqa: E402

T107 = Path("research/results/T107")


def main():
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    qids = json.load(open(T107 / "common_held_60.json"))["qids"]
    rows = {json.loads(l)["qid"]: json.loads(l)
            for l in open(T107 / "s1_binding_rows.jsonl")}
    tok = AutoTokenizer.from_pretrained(CKPT)
    model = AutoModelForSequenceClassification.from_pretrained(CKPT)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    out = []
    for i, qid in enumerate(qids):
        row = rows[qid]
        tables = tables_for(row["doc"])
        gold_tables = set(row["gold_tables"])
        ce_scores, bm_scores = {}, {}
        for ti in range(1, len(tables) + 1):
            cells = cell_universe([tables[ti - 1]])
            if not cells:
                ce_scores[ti], bm_scores[ti] = 0.0, 0.0
                continue
            scores = score_cells(model, tok, row["question"], cells, device)
            ce_scores[ti] = max(scores)
            bm = bm25_scores(row["question"], [dict(c) for c in cells])
            bm_scores[ti] = max(c["score"] for c in bm)

        def topk(score_map, k):
            return sorted(score_map, key=lambda t: -score_map[t])[:k]

        def contains_gold(order):
            # a question is covered if all gold tables are in the selected list;
            # any-gold coverage is reported separately
            return set(order) >= gold_tables

        ce_order = sorted(ce_scores, key=lambda t: -ce_scores[t])
        bm_order = sorted(bm_scores, key=lambda t: -bm_scores[t])
        out.append({
            "qid": qid, "doc": row["doc"], "n_tables": len(tables),
            "gold_tables": sorted(gold_tables),
            "ce_order": ce_order[:5], "bm25_order": bm_order[:5],
            "ce_all_gold_top1": contains_gold(ce_order[:1]),
            "ce_all_gold_top3": contains_gold(ce_order[:3]),
            "bm_all_gold_top1": contains_gold(bm_order[:1]),
            "bm_all_gold_top3": contains_gold(bm_order[:3]),
            "ce_any_gold_top1": bool(set(ce_order[:1]) & gold_tables),
            "ce_any_gold_top3": bool(set(ce_order[:3]) & gold_tables),
            "bm_any_gold_top1": bool(set(bm_order[:1]) & gold_tables),
            "bm_any_gold_top3": bool(set(bm_order[:3]) & gold_tables),
        })
        if (i + 1) % 10 == 0:
            print("done", i + 1, flush=True)
    with (T107 / "r2_table_retrieval_rows.jsonl").open("w") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "n": len(out),
        "ce_all_gold_top1": sum(r["ce_all_gold_top1"] for r in out),
        "ce_all_gold_top3": sum(r["ce_all_gold_top3"] for r in out),
        "bm_all_gold_top1": sum(r["bm_all_gold_top1"] for r in out),
        "bm_all_gold_top3": sum(r["bm_all_gold_top3"] for r in out),
        "ce_any_gold_top1": sum(r["ce_any_gold_top1"] for r in out),
        "ce_any_gold_top3": sum(r["ce_any_gold_top3"] for r in out),
        "bm_any_gold_top1": sum(r["bm_any_gold_top1"] for r in out),
        "bm_any_gold_top3": sum(r["bm_any_gold_top3"] for r in out),
        "n_single_gold": sum(1 for r in out if len(r["gold_tables"]) == 1),
    }
    (T107 / "r2_table_retrieval_summary.json").write_text(
        json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()