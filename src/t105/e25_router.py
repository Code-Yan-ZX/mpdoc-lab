"""T105 E25: learned operation router for AIRA regimes.

A small text model labels a sample of PubTables-QA questions with the operation family
(teacher = Qwen2.5-VL-3B, text-only). A hashed n-gram multinomial Naive Bayes router is
trained on the labels and evaluated on document-disjoint held-out questions. This tests
whether the operation/regime assignment can be learned cheaply instead of written as regex.

Classes: lookup, diff_rows, ratio_rows, compare_rows, max, top2, sum, mean, count,
filtered, other.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

ROOT = Path("/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/data/test.jsonl")
OUT = Path("research/results/T105")
MODEL = "/home/yzx/doct/artifacts/models/Qwen2.5-VL-3B-Instruct"
CLASSES = ["lookup", "diff_rows", "ratio_rows", "compare_rows", "max", "top2",
           "sum", "mean", "count", "filtered", "other"]
PROMPT = """Classify the table question's operation into exactly one class:
- lookup: a specific cell/row/column value
- diff_rows: difference between two named rows or two named values
- ratio_rows: ratio of two named rows or two named values
- compare_rows: which of two rows/values is larger/smaller
- max: the largest/highest value in a column
- top2: difference or ratio between the largest and second-largest values
- sum: total/sum of all values in a column
- mean: average/mean of values
- count: how many rows/entries
- filtered: sum/mean/count over rows satisfying a condition
- other: none of the above

Question: {q}
Return only JSON: {{"operation": "<class>"}}"""


def toks(text):
    return re.findall(r"[a-z0-9]+", str(text).lower())


def features(text):
    words = toks(text)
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
    def __init__(self, dim=1 << 15, alpha=0.3):
        self.dim = dim
        self.alpha = alpha
        self.counts = {c: np.zeros(dim) for c in CLASSES}
        self.prior = {c: 0.0 for c in CLASSES}

    def fit(self, rows):
        totals = Counter()
        for text, label in rows:
            if label not in self.counts:
                continue
            totals[label] += 1
            for feat, count in features(text).items():
                self.counts[label][stable_hash(feat, self.dim)] += count
        n = sum(totals.values())
        for c in CLASSES:
            self.prior[c] = math.log((totals[c] + 1) / (n + len(CLASSES)))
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--label", action="store_true")
    args = parser.parse_args()
    questions = [json.loads(line) for line in open(ROOT)]
    random.Random(0).shuffle(questions)
    sample = questions[: args.n]
    labels_path = OUT / "e25_teacher_labels.jsonl"

    if args.label:
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL, torch_dtype=torch.bfloat16, device_map="cuda:2")
        processor = AutoProcessor.from_pretrained(MODEL)
        with labels_path.open("w") as stream:
            for i, q in enumerate(sample):
                message = processor.apply_chat_template(
                    [{"role": "user", "content": [{"type": "text",
                                                   "text": PROMPT.format(q=q["question"])}]}],
                    tokenize=False, add_generation_prompt=True)
                inputs = processor(text=message, return_tensors="pt").to(model.device)
                with torch.no_grad():
                    generated = model.generate(**inputs, max_new_tokens=20, do_sample=False)
                raw = processor.tokenizer.decode(
                    generated[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
                match = re.search(r"\{.*\}", raw, re.S)
                label = None
                if match:
                    try:
                        label = json.loads(match.group(0)).get("operation")
                    except Exception:
                        label = None
                if label not in CLASSES:
                    label = "other"
                stream.write(json.dumps({"qid": q["qid"], "doc_id": q["doc_id"],
                                         "question": q["question"], "label": label}) + "\n")
                if (i + 1) % 50 == 0:
                    print(i + 1, flush=True)
    if not labels_path.exists():
        raise SystemExit("run with --label first")

    rows = [json.loads(line) for line in open(labels_path)]
    docs = sorted({r["doc_id"] for r in rows})
    random.Random(0).shuffle(docs)
    test_docs = set(docs[: max(1, len(docs) // 3)])
    train = [(r["question"], r["label"]) for r in rows if r["doc_id"] not in test_docs]
    test = [(r["question"], r["label"]) for r in rows if r["doc_id"] in test_docs]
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
              "label_distribution": dict(Counter(r["label"] for r in rows)),
              "per_class": per_class,
              "confusion": dict(Counter(f"{y}->{p}" for p, y in preds))}
    (OUT / "e25_router.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()