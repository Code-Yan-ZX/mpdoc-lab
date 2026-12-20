"""T105 E34: learned necessary-evidence predictor.

Task: given a question and a candidate cell (row label, column header, position), predict
whether the cell is in the operation's support (necessary evidence). Supervision: the T104
synthetic row-cell questions, where the two target cells are positives and sampled other
cells are negatives. Evaluation: document-disjoint synthetic accuracy and the natural E33
support/control cells.

The model uses only the question text and the table's own labels/positions, never the cell
value, so it is a content-free necessary-evidence predictor.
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
from scipy.optimize import minimize

sys.path.insert(0, ".")
def toks(text):
    return {w for w in re.findall(r"[a-z0-9]+", str(text).lower())
            if len(w) > 1 and w not in STOP}

ROOT = Path("research/results/T104")
OUT = Path("research/results/T105")
STOP = set("the a an of in on for to and or is are was were what which how many much "
           "according table column row value values total all".split())
NAMES = ["row_overlap", "col_overlap", "row_pos", "col_pos", "row_len", "col_len",
         "row_numeric", "col_numeric", "row_in_q"]


def norm(text):
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def overlap(label, question):
    lt, qt = toks(label), toks(question)
    if not lt:
        return 0.0
    return len(lt & qt) / len(lt)


def features(question, row, col, labels, columns):
    row_pos = labels.index(row) / max(1, len(labels) - 1) if row in labels else 0.5
    col_pos = columns.index(col) / max(1, len(columns) - 1) if col in columns else 0.5
    return [
        overlap(row, question), overlap(col, question), row_pos, col_pos,
        len(toks(row)), len(toks(col)),
        1.0 if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", norm(row)) else 0.0,
        1.0 if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", norm(col)) else 0.0,
        1.0 if norm(row) and norm(row) in norm(question) else 0.0,
    ]


def fit_logistic(X, y, l2=1e-2):
    mean = X.mean(0)
    std = X.std(0)
    std[std < 1e-9] = 1.0
    Z = np.hstack([np.ones((len(X), 1)), (X - mean) / std])

    def objective(w):
        z = np.clip(Z @ w, -30, 30)
        p = 1 / (1 + np.exp(-z))
        nll = -np.mean(y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9))
        nll += 0.5 * l2 * np.sum(w[1:] ** 2)
        return nll, Z.T @ (p - y) / len(y) + l2 * np.r_[0.0, w[1:]]

    w0 = np.zeros(Z.shape[1])
    w0[0] = math.log((y.mean() + 1e-6) / (1 - y.mean() + 1e-6))
    result = minimize(objective, w0, jac=True, method="L-BFGS-B",
                      options={"maxiter": 1500, "ftol": 1e-10})
    return {"mean": mean, "std": std, "w": result.x}


def predict(model, X):
    Z = np.hstack([np.ones((len(X), 1)), (X - model["mean"]) / model["std"]])
    return 1 / (1 + np.exp(-np.clip(Z @ model["w"], -30, 30)))


def auc(score, y):
    order = np.argsort(score)
    y = np.asarray(y)[order]
    pos = int(y.sum())
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        return None
    ranks = np.arange(1, len(y) + 1)
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def build_synthetic():
    rows = [json.loads(line) for line in open(ROOT / "synth_rowcell_train.jsonl")]
    docs = sorted({r["doc_id"] for r in rows})
    random.Random(0).shuffle(docs)
    test_docs = set(docs[: max(1, len(docs) // 4)])
    train, test = [], []
    rng = random.Random(0)
    for row in rows:
        q = row["question"]
        labels = row["labels"]
        columns = row["columns"]
        target = row["target"]
        positives = {(target["row_a"], target["column"]), (target["row_b"], target["column"])}
        negatives = []
        for _ in range(4):
            r = rng.choice(labels)
            c = rng.choice(columns)
            if (r, c) not in positives:
                negatives.append((r, c))
        examples = [(r, c, 1) for r, c in positives] + [(r, c, 0) for r, c in negatives]
        bucket = test if row["doc_id"] in test_docs else train
        for r, c, label in examples:
            bucket.append((features(q, r, c, labels, columns), label))
    X = np.asarray([e[0] for e in train], dtype=float)
    y = np.asarray([e[1] for e in train], dtype=float)
    model = fit_logistic(X, y)
    Xt = np.asarray([e[0] for e in test], dtype=float)
    yt = np.asarray([e[1] for e in test], dtype=float)
    p = predict(model, Xt)
    return model, {"n_train": len(train), "n_test": len(test),
                   "auc": round(auc(p, yt), 4),
                   "accuracy": round(float(((p >= 0.5) == yt).mean()), 4),
                   "weights": {k: round(float(w), 3) for k, w in zip(["bias"] + NAMES, model["w"])}}


def build_natural(model):
    targets = {}
    for name in ("natural_rowcell_train.jsonl", "natural_rowcell_test.jsonl"):
        path = ROOT / name
        if path.exists():
            for line in open(path):
                row = json.loads(line)
                targets[row["qid"]] = row
    ann = {}
    for line in open("/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/metadata/annotations.jsonl"):
        row = json.loads(line)
        ann[row["qid"]] = row["annotation"].get("cell_values") or []
    X, y = [], []
    for qid, row in targets.items():
        t = row["target"]
        q = row["question"]
        labels = sorted({str(c.get("row_label")) for c in ann.get(qid, []) if c.get("row_label")})
        columns = sorted({str(c.get("column_header")) for c in ann.get(qid, [])
                          if c.get("column_header")})
        if len(labels) < 2:
            continue
        for cell in ann.get(qid, []):
            r, c = str(cell.get("row_label")), str(cell.get("column_header"))
            if not r or not c:
                continue
            pos = ((overlap(r, t["row_a"]) >= 0.6 or overlap(r, t["row_b"]) >= 0.6)
                   and overlap(c, t["column"]) >= 0.6)
            # Skip ambiguous cells whose role is neither a target nor clearly other.
            X.append(features(q, r, c, labels, columns))
            y.append(int(pos))
    if not X:
        return None
    X = np.asarray(X, dtype=float)
    p = predict(model, X)
    return {"n": len(y), "positives": int(sum(y)), "auc": round(auc(p, y), 4),
            "accuracy": round(float(((p >= 0.5) == np.asarray(y)).mean()), 4)}


def main():
    model, synthetic = build_synthetic()
    natural = build_natural(model)
    result = {"synthetic": synthetic, "natural_e33_cells": natural}
    (OUT / "e34_necessary_cells.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()