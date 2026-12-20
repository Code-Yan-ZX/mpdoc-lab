"""T105 E28: learned sufficiency certificate from multi-view agreement.

The hard 2-of-3 rule answers 23/46 at 82.6% precision. Here a small model learns, from
view-agreement features only (no gold content), the probability that the consensus answer is
correct, and a risk-coverage frontier is evaluated with leave-one-document-out predictions.

Features: agreeing-view count, pairwise value distances, value spread, operation, number of
evidence images, mean magnitude. Label: consensus answer correct.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path("research/results/T105")
OUT = ROOT / "e28_learned_certificate.json"


def correct(value, gold):
    try:
        return int(abs(float(value) - float(str(gold).replace(",", "")))
                   <= max(1e-6, 1e-4 * abs(float(gold))))
    except Exception:
        return 0


def load(name):
    return {r["qid"]: r for r in json.load(open(ROOT / name))}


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
                      options={"maxiter": 1000, "ftol": 1e-9})
    return {"mean": mean, "std": std, "w": result.x}


def predict(model, X):
    Z = np.hstack([np.ones((len(X), 1)), (X - model["mean"]) / model["std"]])
    return 1 / (1 + np.exp(-np.clip(Z @ model["w"], -30, 30)))


def main():
    views = {
        "3b_full": load("e21_vlm_fullpage.json"),
        "3b_crop": load("e21_vlm_crop.json"),
        "8b_crop": load("e21_vlm_crop_8b.json"),
    }
    qids = list(views["3b_full"])
    rows = []
    for qid in qids:
        values = [views[name][qid].get("value") for name in views]
        gold = views["3b_full"][qid]["gold"]
        known = [v for v in values if v is not None]
        counts = Counter(round(v, 6) for v in known)
        consensus, agree = counts.most_common(1)[0] if counts else (None, 0)
        dists = [abs(a - b) / max(1.0, abs(a), abs(b))
                 for a, b in [(values[0], values[1]), (values[0], values[2]),
                              (values[1], values[2])]
                 if a is not None and b is not None]
        spread = (max(known) - min(known)) / max(1.0, abs(np.mean(known))) if known else 1.0
        op = views["3b_full"][qid].get("pred", {}).get("op", "diff")
        q = views["3b_full"][qid]
        n_images = len(q.get("images") or [])
        feats = [agree, max(dists) if dists else 1.0, np.mean(dists) if dists else 1.0,
                 spread, 1.0 if op == "ratio" else 0.0, n_images,
                 math.log1p(abs(np.mean(known))) if known else 0.0,
                 1.0 if len(known) == 3 else 0.0]
        rows.append({"qid": qid, "doc": qid.split("__")[0], "features": feats,
                     "label": correct(consensus, gold), "consensus": consensus,
                     "agree": agree, "gold": gold})
    X = np.asarray([r["features"] for r in rows], dtype=float)
    y = np.asarray([r["label"] for r in rows], dtype=float)
    docs = sorted({r["doc"] for r in rows})
    p = np.zeros(len(rows))
    for doc in docs:
        train = [i for i, r in enumerate(rows) if r["doc"] != doc]
        test = [i for i, r in enumerate(rows) if r["doc"] == doc]
        model = fit_logistic(X[train], y[train])
        p[test] = predict(model, X[test])
    # AUC
    order = np.argsort(p)
    ranks = np.empty(len(p))
    ranks[order] = np.arange(1, len(p) + 1)
    pos = y.sum()
    neg = len(y) - pos
    auc = (ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg) if pos and neg else None
    curve = []
    order = np.argsort(-p)
    for frac in (0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0):
        k = max(1, int(frac * len(rows)))
        chosen = order[:k]
        curve.append({"coverage": round(k / len(rows), 3), "k": k,
                      "accuracy": round(float(y[chosen].mean()), 3)})
    result = {"n": len(rows), "base_rate": round(float(y.mean()), 4),
              "auc": round(float(auc), 4) if auc else None,
              "hard_2of3": {"coverage": round(sum(1 for r in rows if r["agree"] >= 2) / len(rows), 3),
                            "accuracy": round(float(np.mean([r["label"] for r in rows if r["agree"] >= 2])), 3)},
              "curve": curve,
              "rows": [{"qid": r["qid"], "p": round(float(pi), 4), "label": r["label"],
                        "agree": r["agree"]} for r, pi in zip(rows, p)]}
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()