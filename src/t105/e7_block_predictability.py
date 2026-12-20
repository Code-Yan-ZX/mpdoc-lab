"""T105 E7: is the pivotal block of an order statistic identifiable from structure?

The symbolic influence policy cannot localize the cell containing the maximum beyond
chance when only observed values and block position are used (AUC 0.519). Here we add
observed row labels and column-header semantics (e.g. total/sum/mean rows, percent
columns) and ask whether the block containing the true maximum (or either top-2 value) is
predictable on document-disjoint data.

A positive AUC would justify a learned/structural influence prior for order statistics; a
chance-level AUC is a strong boundary result: without a formal constraint (total identity,
sorted order, domain bound), the pivotal cell is not identifiable from observed structure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, ".")
from src.t105.common import iter_instances  # noqa: E402

OUT = Path("research/results/T105")
BLOCK = 4
RATE = 0.4
TOTAL_WORDS = re.compile(
    r"\b(total|totals|sum|overall|combined|aggregate|mean|average|avg|all)\b", re.I)
PERCENT_WORDS = re.compile(r"(%|percent|percentage|rate|ratio|proportion|fraction)", re.I)


def doc_split(doc):
    return "dev" if int(hashlib.sha256(doc.encode()).hexdigest()[:8], 16) % 2 == 0 else "test"


def auc(score, y):
    order = np.argsort(score)
    y = np.asarray(y)[order]
    pos = int(y.sum())
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        return None
    ranks = np.arange(1, len(y) + 1)
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def fit_logistic(X, y, l2=1e-2):
    mu = X.mean(0)
    sd = X.std(0)
    sd[sd < 1e-9] = 1.0
    Z = np.hstack([np.ones((len(X), 1)), (X - mu) / sd])

    def objective(w):
        z = np.clip(Z @ w, -30, 30)
        p = 1 / (1 + np.exp(-z))
        nll = -np.mean(y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9))
        nll += 0.5 * l2 * np.sum(w[1:] ** 2)
        grad = Z.T @ (p - y) / len(y) + l2 * np.r_[0.0, w[1:]]
        return nll, grad

    w0 = np.zeros(Z.shape[1])
    w0[0] = np.log((y.mean() + 1e-6) / (1 - y.mean() + 1e-6))
    result = minimize(objective, w0, jac=True, method="L-BFGS-B",
                      options={"maxiter": 1000, "ftol": 1e-9})
    return mu, sd, result.x


def predict(model, X):
    mu, sd, w = model
    Z = np.hstack([np.ones((len(X), 1)), (X - mu) / sd])
    return 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))


def collect(max_instances=1500, min_values=10, topk=1):
    rows = []
    rng = np.random.default_rng(0)
    n_inst = 0
    for inst in iter_instances(min_values=min_values):
        if n_inst >= max_instances:
            break
        n_inst += 1
        rows_sorted = inst.rows
        blocks = [rows_sorted[i:i + BLOCK] for i in range(0, len(rows_sorted), BLOCK)]
        if len(blocks) < 3:
            continue
        values = inst.values
        ordered = sorted(values.values(), reverse=True)
        if len(ordered) < topk:
            continue
        threshold = ordered[topk - 1]
        pivotal = {r for r, v in values.items() if v >= threshold}
        observed = {r: v for r, v in values.items() if rng.random() < RATE}
        pivotal_missing = {r for r in pivotal if r not in observed}
        if not pivotal_missing:
            continue
        obs_vals = list(observed.values())
        if not obs_vals:
            continue
        gmean = float(np.mean(obs_vals))
        gstd = float(np.std(obs_vals))
        header_pct = 1.0 if PERCENT_WORDS.search(inst.header or "") else 0.0
        block_means = []
        block_feats = []
        for bi, block in enumerate(blocks):
            ov = [observed[r] for r in block if r in observed]
            labels = " ".join(inst.labels.get(r, "") for r in block)
            mean = float(np.mean(ov)) if ov else gmean
            block_means.append(mean)
            block_feats.append([
                bi / max(1, len(blocks) - 1),
                mean, float(np.max(ov)) if ov else gmean,
                float(np.min(ov)) if ov else gmean,
                float(np.std(ov)) if ov else gstd,
                len(ov) / len(block),
                len(block),
                1.0 if TOTAL_WORDS.search(labels) else 0.0,
                len(set(re.findall(r"[a-z]+", labels.lower()))),
                header_pct,
                float(np.mean([len(x) for x in labels.split()])) if labels.split() else 0.0,
                n_inst / 10000.0,
            ])
        # Add rank of block mean among blocks.
        order = np.argsort(block_means)
        rank = np.empty(len(block_means))
        rank[order] = np.arange(len(block_means)) / max(1, len(block_means) - 1)
        for bi, feats in enumerate(block_feats):
            feats.append(float(rank[bi]))
            rows.append({
                "doc": inst.doc_id, "op": "max" if topk == 1 else "top2",
                "label": int(any(r in pivotal_missing for r in blocks[bi])),
                "features": feats,
            })
    return rows, n_inst


def run(max_instances=1500, min_values=10):
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    result = {"experiment": "T105 E7 order-statistic block predictability",
              "block": BLOCK, "observed_rate": RATE, "by_target": {}}
    for topk, name in ((1, "max"), (2, "top2")):
        rows, n_inst = collect(max_instances=max_instances, min_values=min_values, topk=topk)
        dev = [r for r in rows if doc_split(r["doc"]) == "dev"]
        test = [r for r in rows if doc_split(r["doc"]) == "test"]
        Xdev = np.asarray([r["features"] for r in dev], dtype=float)
        ydev = np.asarray([r["label"] for r in dev], dtype=float)
        Xtest = np.asarray([r["features"] for r in test], dtype=float)
        ytest = np.asarray([r["label"] for r in test], dtype=float)
        model = fit_logistic(Xdev, ydev)
        p = predict(model, Xtest)
        # Single-feature AUCs.
        singles = {}
        names = ["position", "obs_mean", "obs_max", "obs_min", "obs_std", "obs_frac",
                 "block_size", "total_word", "label_diversity", "header_pct",
                 "label_token_len", "instance_index", "mean_rank"]
        for j, name_j in enumerate(names):
            a = auc(Xtest[:, j], ytest)
            singles[name_j] = round(a, 4) if a is not None else None
        result["by_target"][name] = {
            "instances": n_inst,
            "examples": len(rows),
            "dev": len(dev), "test": len(test),
            "positive_rate": round(float(ytest.mean()), 4),
            "target": "missing_pivotal_block",
            "auc_model": round(auc(p, ytest), 4),
            "auc_position": singles["position"],
            "single_feature_auc": singles,
            "weights": {k: round(float(w), 4) for k, w in
                        zip(["bias"] + names, model[2])},
        }
        print(name, json.dumps(result["by_target"][name], indent=2))
    result["elapsed_sec"] = round(time.time() - started, 1)
    (OUT / "e7_block_predictability.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-instances", type=int, default=1500)
    parser.add_argument("--min-values", type=int, default=10)
    args = parser.parse_args()
    run(max_instances=args.max_instances, min_values=args.min_values)


if __name__ == "__main__":
    main()