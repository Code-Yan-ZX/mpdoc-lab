"""T107 R1: learned structural cell retriever (cross-encoder) + held-out evaluation.

Trains ms-marco-MiniLM-L-6-v2 to score (question, cell_text) pairs on the dev documents,
with gold evidence cells as positives and (a) role-swapped decoys, (b) BM25 hard
negatives, (c) random cells as negatives. Evaluates on document-disjoint held-out docs:
containment recall@k, independent top-n exact, column-consistent joint top-n exact, and
BM25-top50 reranking.

Run (GPU 2):
  python -m src.t107.retriever_train --mode both
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, ".")

from src.t107.e1_rescore import revised_gold  # noqa: E402
from src.t107.e1_llm_binding import answer_ok  # noqa: E402
from src.t107.s1_binding_benchmark import (  # noqa: E402
    cell_universe, ordered, tables_for,
)
from src.t107.s2_decoy_binding import build_pool, cell_lookup  # noqa: E402

T107 = Path("research/results/T107")
MODEL_SNAPSHOT = (
    "/DataDisk1/yzx/hf_cache/hub/models--cross-encoder--ms-marco-MiniLM-L-6-v2/"
    "snapshots/233902d25c440f23af6f7d6e94d2946bac0bee0a")
CKPT = "/DataDisk1/yzx/doct/artifacts/T107/ce_retriever"
MAX_LEN = 192


def load_rows():
    rows = [json.loads(line) for line in open(T107 / "s1_binding_rows.jsonl")]
    return [r for r in rows if r.get("clean")]


def build_train_examples(rows, docs, seed=20261222):
    rng = random.Random(seed)
    examples = []
    for row in rows:
        if row["doc"] not in docs:
            continue
        tables = tables_for(row["doc"])
        lookup = cell_lookup(tables)
        gold = set(map(tuple, row["gold"])) & set(lookup)
        pool, _ = build_pool(row, tables, lookup)
        neg_candidates = set(pool) - gold
        # BM25 hard negatives from S1 top cells
        for c in row.get("top_cells", [])[:30]:
            k = (c["t"], c["r"], c["c"])
            if k not in gold:
                neg_candidates.add(k)
        # random negatives
        all_keys = list(lookup.keys())
        for _ in range(min(8, len(all_keys))):
            k = all_keys[rng.randrange(len(all_keys))]
            if k not in gold:
                neg_candidates.add(k)
        neg = list(neg_candidates)
        rng.shuffle(neg)
        cap = max(8, 4 * len(gold))
        neg = neg[:cap]
        q = row["question"]
        for k in gold:
            if k in lookup:
                examples.append((q, lookup[k]["text"], 1))
        for k in neg:
            if k in lookup:
                examples.append((q, lookup[k]["text"], 0))
    rng.shuffle(examples)
    return examples


def train(rows, dev_docs, epochs=2, batch=32, lr=2e-5):
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    examples = build_train_examples(rows, dev_docs)
    print("train examples", len(examples), flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_SNAPSHOT)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_SNAPSHOT)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    rng = random.Random(0)
    for epoch in range(epochs):
        rng.shuffle(examples)
        total, steps = 0.0, 0
        for i in range(0, len(examples), batch):
            chunk = examples[i:i + batch]
            qs = [x[0] for x in chunk]
            cs = [x[1] for x in chunk]
            ys = torch.tensor([float(x[2]) for x in chunk], device=device)
            enc = tok(qs, cs, truncation=True, max_length=MAX_LEN,
                      padding=True, return_tensors="pt").to(device)
            logits = model(**enc).logits.squeeze(-1)
            loss = loss_fn(logits, ys)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item())
            steps += 1
            if steps % 50 == 0:
                print(f"epoch {epoch} step {steps} loss {total/steps:.4f}", flush=True)
        print(f"epoch {epoch} mean loss {total/max(1,steps):.4f}", flush=True)
    Path(CKPT).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(CKPT)
    tok.save_pretrained(CKPT)
    print("saved", CKPT, flush=True)


def score_cells(model, tok, question, cells, device, batch=64):
    texts = [c["text"] for c in cells]
    scores = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            qs = [question] * len(texts[i:i + batch])
            enc = tok(qs, texts[i:i + batch], truncation=True, max_length=MAX_LEN,
                      padding=True, return_tensors="pt").to(device)
            logits = model(**enc).logits.squeeze(-1)
            scores.extend(logits.detach().float().cpu().tolist())
    return scores


def top_set_from_cells(cells, n):
    return {(c["t"], c["r"], c["c"]) for c in ordered(cells)[:n]}


def column_joint_top_set(cells, n):
    by_col = collections.defaultdict(list)
    for cell in cells:
        by_col[(cell["t"], cell["c"])].append(cell)
    best = None
    for key, group in by_col.items():
        chosen = ordered(group)[:n]
        set_ = {(c["t"], c["r"], c["c"]) for c in chosen}
        if len(set_) < n:
            continue
        value = sum(c["score"] for c in chosen)
        cand = (len({c["r"] for c in chosen}) == n, value, key)
        if best is None or cand > best[0]:
            best = (cand, set_)
    return best[1] if best else set()


def evaluate(rows, held_docs):
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tok = AutoTokenizer.from_pretrained(CKPT)
    model = AutoModelForSequenceClassification.from_pretrained(CKPT)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    out = []
    t0 = time.time()
    for idx, row in enumerate(rows):
        if row["doc"] not in held_docs:
            continue
        tables = tables_for(row["doc"])
        cells = cell_universe(tables)
        scores = score_cells(model, tok, row["question"], cells, device)
        for cell, score in zip(cells, scores):
            cell["score"] = round(score, 6)
        gold = set(map(tuple, row["gold"]))
        n = len(gold)
        ranks = []
        order = ordered(cells)
        rank_map = {}
        for i, c in enumerate(order, 1):
            k = (c["t"], c["r"], c["c"])
            if k in gold and k not in rank_map:
                rank_map[k] = i
        ranks = sorted(rank_map.get(g, 10 ** 9) for g in gold)
        row_out = {
            "qid": row["qid"], "doc": row["doc"], "case_name": row["case_name"],
            "n_gold": n, "universe": len(cells), "gold_ranks": ranks,
            "contain": {str(k): int(ranks[-1] <= k) for k in (1, 3, 5, 10, 20, 50)},
            "independent_exact": top_set_from_cells(cells, n) == gold,
            "column_joint_exact": column_joint_top_set(cells, n) == gold,
            "bm25_top_cells": row.get("top_cells", []),
        }
        out.append(row_out)
        if (idx + 1) % 25 == 0:
            print(f"eval {idx+1} elapsed {time.time()-t0:.1f}s", flush=True)
    with (T107 / "r1_retriever_eval_rows.jsonl").open("w") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "n": len(out),
        "containment": {k: sum(r["contain"][str(k)] for r in out) for k in (1, 3, 5, 10, 20, 50)},
        "independent_exact": sum(r["independent_exact"] for r in out),
        "column_joint_exact": sum(r["column_joint_exact"] for r in out),
        "by_case": {},
    }
    for case, group in collections.Counter(r["case_name"] for r in out).items():
        sub = [r for r in out if r["case_name"] == case]
        summary["by_case"][case] = {
            "n": len(sub),
            "contain10": sum(r["contain"]["10"] for r in sub),
            "independent_exact": sum(r["independent_exact"] for r in sub),
            "column_joint_exact": sum(r["column_joint_exact"] for r in sub),
        }
    (T107 / "r1_retriever_eval_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "by_case"}, indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="both", choices=["train", "eval", "both"])
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    rows = load_rows()
    split = json.load(open(T107 / "split.json"))
    dev = set(split["dev_docs"])
    held = set(split["heldout_docs"])
    if args.mode in ("train", "both"):
        train(rows, dev, epochs=args.epochs)
    if args.mode in ("eval", "both"):
        evaluate(rows, held)


if __name__ == "__main__":
    main()