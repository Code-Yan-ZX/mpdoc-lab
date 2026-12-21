"""T105 E58: selective general QA by cross-system agreement with DocLens.

DocLens answers 112/160 (70.0%) at full coverage; our general reader is weaker (32.9% 3B).
Can a certificate over **agreement between DocLens and our reader** select a high-precision
subset? Features are available at inference (DocLens answer, our answer, agreement, group,
our top2/top4 agreement); the label is whether DocLens is correct. Leave-one-document-out.

If precision at 50% coverage is well above 70%, the semantic arm of AIRA-H can be a selective
system rather than always-DocLens. If not, DocLens alone is the best semantic arm.

Outputs: research/results/T105/e58_selective_doclens.json
"""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

OUT = Path("research/results/T105")
GROUPS = ("single", "multi", "NA", "unannotated")


def norm(text):
    return re.sub(r"\s+", " ", str(text or "").lower()).strip()


def tokens(text):
    return set(re.findall(r"[a-z0-9.]+", norm(text)))


def jaccard(a, b):
    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def fit_logistic(X, y, l2=1e-1):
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
    res = minimize(objective, w0, jac=True, method="L-BFGS-B",
                   options={"maxiter": 2000, "ftol": 1e-10})
    return {"mean": mean, "std": std, "w": res.x}


def predict(model, X):
    Z = np.hstack([np.ones((len(X), 1)), (X - model["mean"]) / model["std"]])
    return 1 / (1 + np.exp(-np.clip(Z @ model["w"], -30, 30)))


def main():
    doclens = {}
    for line in open("research/results/T049/judgments.jsonl"):
        row = json.loads(line)
        if row["arm"] == "B_doclens" and row["split"] == "formal":
            rj = row.get("raw_judgment") or {}
            doclens[(rj.get("doc_id"), rj.get("question"))] = {
                "score": bool(row.get("score")),
                "answer": rj.get("predicted_answer"),
                "group": row.get("group"),
            }
    ours = {(r["doc_id"], r["question"]): r
            for r in json.load(open(OUT / "e50_doclens_compare_3b.json"))["rows"]}
    rows = []
    for key, d in doclens.items():
        o = ours.get(key)
        if not o:
            continue
        da, oa = d["answer"], o.get("answer_top2")
        rows.append({
            "doc": key[0] or "unknown", "group": d["group"] or "unknown",
            "doclens_correct": d["score"],
            "features": [
                jaccard(oa, da),
                1.0 if norm(oa) == norm(da) else 0.0,
                1.0 if o.get("agree") else 0.0,
                len(tokens(oa)) / 10.0,
                len(tokens(da)) / 10.0,
                1.0 if norm(oa) in ("not answerable", "none", "") else 0.0,
            ] + [1.0 if (d["group"] or "") == g else 0.0 for g in GROUPS],
        })
    y = np.array([int(r["doclens_correct"]) for r in rows])
    docs = sorted({r["doc"] for r in rows})
    pred = np.zeros(len(rows))
    for doc in docs:
        train = [i for i, r in enumerate(rows) if r["doc"] != doc]
        test = [i for i, r in enumerate(rows) if r["doc"] == doc]
        if not test or len(train) < 20:
            continue
        ytr = y[train]
        if ytr.sum() == 0 or ytr.sum() == len(ytr):
            continue
        model = fit_logistic(np.array([rows[i]["features"] for i in train]), ytr)
        pred[test] = predict(model, np.array([rows[i]["features"] for i in test]))
    order = np.argsort(-pred)
    frontier = {}
    for coverage in (0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0):
        k = max(1, int(round(coverage * len(y))))
        picked = order[:k]
        frontier[str(coverage)] = {
            "n": k,
            "precision": round(float(y[picked].mean()), 4),
            "doclens_precision": round(float(
                np.mean([rows[i]["doclens_correct"] for i in picked])), 4),
        }
    result = {
        "n": len(rows),
        "documents": len(docs),
        "always_doclens": round(float(y.mean()), 4),
        "frontier_learned": frontier,
        "feature_names": ["jaccard", "exact", "top2_top4_agree", "ours_len", "doclens_len",
                          "ours_notanswerable"] + [f"group_{g}" for g in GROUPS],
        "weights": None,
    }
    (OUT / "e58_selective_doclens.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()