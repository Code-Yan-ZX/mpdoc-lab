"""T105 E26: learned regime router with rule-derived supervision.

E25's router distilled a weak 3B teacher. Here the supervision is the transparent regex
taxonomy over all 2,086 PubTables-QA questions, and the question is whether a cheap hashed
n-gram model can reproduce the regime assignment on document-disjoint questions. This is a
learned router for AIRA's regime dispatch, not a full natural-language compiler.
"""
from __future__ import annotations

import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from src.t105.natural_denominators import category  # noqa: E402

ROOT = Path("/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/data/test.jsonl")
OUT = Path("research/results/T105")
CLASSES = ["order_stat", "order_range", "simple_sum", "filtered_sum", "sum_other",
           "row_cell", "count_rows", "mean", "other"]


def features(text):
    words = re.findall(r"[a-z0-9]+", str(text).lower())
    feats = Counter()
    for w in words:
        feats["u:" + w] += 1
    for a, b in zip(words, words[1:]):
        feats["b:" + a + "_" + b] += 1
    return feats


def stable_hash(text, dim):
    value = 0
    for ch in text:
        value = (value * 131 + ord(ch)) & 0xFFFFFFFF
    return value % dim


class NB:
    def __init__(self, dim=1 << 15, alpha=0.2):
        self.dim = dim
        self.alpha = alpha

    def fit(self, rows):
        self.counts = {c: np.zeros(self.dim) for c in CLASSES}
        totals = Counter()
        for text, label in rows:
            totals[label] += 1
            for feat, count in features(text).items():
                self.counts[label][stable_hash(feat, self.dim)] += count
        n = sum(totals.values())
        self.prior = {c: math.log((totals[c] + 1) / (n + len(CLASSES))) for c in CLASSES}
        for c in CLASSES:
            self.counts[c] += self.alpha
            self.counts[c] /= self.counts[c].sum()

    def predict(self, text):
        best = (None, -1e18)
        for c in CLASSES:
            score = self.prior[c]
            for feat, count in features(text).items():
                score += count * math.log(self.counts[c][stable_hash(feat, self.dim)])
            if score > best[1]:
                best = (c, score)
        return best[0]


def main():
    questions = [json.loads(line) for line in open(ROOT)]
    rows = [(q, category(q), q["doc_id"]) for q in questions]
    docs = sorted({r[2] for r in rows})
    random.Random(0).shuffle(docs)
    test_docs = set(docs[: max(1, len(docs) // 3)])
    train = [(q["question"], label) for q, label, doc in rows if doc not in test_docs]
    test = [(q["question"], label) for q, label, doc in rows if doc in test_docs]
    model = NB()
    model.fit(train)
    preds = [(model.predict(text), label) for text, label in test]
    acc = sum(p == y for p, y in preds) / len(preds) if preds else None
    per_class = {}
    for c in CLASSES:
        tp = sum(1 for p, y in preds if p == c and y == c)
        fp = sum(1 for p, y in preds if p == c and y != c)
        fn = sum(1 for p, y in preds if p != c and y == c)
        per_class[c] = {"tp": tp, "fp": fp, "fn": fn,
                        "precision": round(tp / (tp + fp), 3) if tp + fp else None,
                        "recall": round(tp / (tp + fn), 3) if tp + fn else None}
    result = {"n": len(rows), "train": len(train), "test": len(test),
              "test_docs": len(test_docs), "accuracy": round(acc, 4) if acc else None,
              "distribution": dict(Counter(r[1] for r in rows)),
              "per_class": per_class,
              "confusion": dict(Counter(f"{y}->{p}" for p, y in preds))}
    (OUT / "e26_router.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()