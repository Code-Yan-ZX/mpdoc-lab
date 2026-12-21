"""T105 E46: a document-disjoint learned router on the 116 numeric questions.

E42 routes with keywords (96.6%). This experiment asks whether the operation family can be
learned from the question text alone, with documents held out. Features are hashed word
unigrams/bigrams; the model is a softmax classifier with L2. Evaluation is
leave-one-document-out over the 48 PubTables-QA documents.

The point is not to beat the keyword rules but to delimit the compiler problem: if a simple
learned router matches the rules in-scope, the open problem is free-form/non-numeric
questions, not the numeric taxonomy.

Outputs: research/results/T105/e46_learned_router.json
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

OUT = Path("research/results/T105")
ROOT = Path("research/results/T104")
FAMILIES = ("rowcell", "order", "sum")
STOP = set("the a an of in on for to and or is are was were what which how many much "
           "according table column row value values total all under across".split())


def tokens(text):
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower())
             if len(w) > 1 and w not in STOP]
    feats = words + [f"{a}_{b}" for a, b in zip(words, words[1:])]
    return feats


def doc_of(qid):
    match = re.match(r"(PMC\d+)", qid)
    return match.group(1) if match else qid.split("__")[0]


def build():
    rows = []
    for name in ("pubtables_cell_full.json", "pubtables_extremes.json",
                 "pubtables_sum_policy40.json"):
        family = ("rowcell" if "cell" in name else "order" if "extreme" in name else "sum")
        for row in json.load(open(ROOT / name)):
            rows.append({"qid": row["qid"], "doc": doc_of(row["qid"]),
                         "question": row["question"], "family": family})
    vocab = Counter()
    for row in rows:
        vocab.update(set(tokens(row["question"])))
    vocab = {tok: i for i, tok in enumerate(sorted(vocab))}
    for row in rows:
        vec = np.zeros(len(vocab), dtype=float)
        for tok in tokens(row["question"]):
            if tok in vocab:
                vec[vocab[tok]] = 1.0
        row["x"] = vec
    return rows, len(vocab)


def fit_softmax(X, y, n_classes=3, l2=1e-2, iters=2000):
    n, d = X.shape
    Y = np.zeros((n, n_classes))
    Y[np.arange(n), y] = 1.0
    W = np.zeros((d, n_classes))

    def objective(wflat):
        W = wflat.reshape(d, n_classes)
        logits = X @ W
        logits -= logits.max(1, keepdims=True)
        logp = logits - np.log(np.exp(logits).sum(1, keepdims=True))
        loss = -np.mean((Y * logp).sum(1)) + 0.5 * l2 * np.sum(W ** 2)
        grad = X.T @ (np.exp(logp) - Y) / n + l2 * W
        return loss, grad.ravel()

    res = minimize(objective, W.ravel(), jac=True, method="L-BFGS-B",
                   options={"maxiter": iters, "ftol": 1e-10})
    return res.x.reshape(d, n_classes)


def predict(W, X):
    logits = X @ W
    logits -= logits.max(1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(1, keepdims=True)


def main():
    rows, d = build()
    docs = sorted({r["doc"] for r in rows})
    gold = np.array([FAMILIES.index(r["family"]) for r in rows])
    pred = np.zeros(len(rows), dtype=int)
    for doc in docs:
        train = [i for i, r in enumerate(rows) if r["doc"] != doc]
        test = [i for i, r in enumerate(rows) if r["doc"] == doc]
        if not train or not test:
            continue
        X = np.vstack([rows[i]["x"] for i in train])
        y = gold[train]
        W = fit_softmax(X, y)
        probs = predict(W, np.vstack([rows[i]["x"] for i in test]))
        pred[test] = probs.argmax(1)
    accuracy = float((pred == gold).mean())
    confusion = {}
    for true, p in zip(gold, pred):
        key = f"{FAMILIES[true]}->{FAMILIES[p]}"
        confusion[key] = confusion.get(key, 0) + 1
    # Keyword router from E42 on the same rows.
    routed = json.load(open(OUT / "e42_regime_policy.json"))["rows"]
    keyword = {r["qid"]: r["routed_family"] for r in routed}
    kw_ok = sum(1 for r in rows
                if keyword.get(r["qid"], "other") == r["family"])
    result = {
        "questions": len(rows),
        "documents": len(docs),
        "features": d,
        "learned_accuracy": round(accuracy, 4),
        "learned_correct": int((pred == gold).sum()),
        "confusion": confusion,
        "keyword_accuracy": round(kw_ok / len(rows), 4),
        "keyword_correct": kw_ok,
        "majority_baseline": round(max(Counter(r["family"] for r in rows).values())
                                   / len(rows), 4),
    }
    (OUT / "e46_learned_router.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()