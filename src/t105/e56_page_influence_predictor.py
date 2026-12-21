"""T105 E56: can a cheap predictor rank page-level decision value above relevance?

E49/E53 provide counterfactual page operations on 58 MMLongBench questions: dropping a gold
page (2–3-page questions) or adding a nearby non-gold page, with the answer-change label.
This experiment asks whether features available **before reading the page**—ColPali rank,
page position, document length, question/task, operation type, base-answer shape—predict
answer change better than ColPali rank alone.

Gold-page identity is never a feature (it is not known at inference); it is reported only as
an upper bound. Evaluation is leave-one-document-out.

Outputs: research/results/T105/e56_page_influence_predictor.json
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

OUT = Path("research/results/T105")
PAGES = Path("/home/yzx/doct/artifacts/pagecache/dpi150")
TOPPAGES = Path("/home/yzx/doct/artifacts/data/MMLongBench/query_top_pages/top_pages_k30_full.json")
TASKS = ("lookup", "count", "enumerate", "compare", "derive")


def doc_of(row):
    return row.get("doc") or row.get("doc_id")


def norm(text):
    return re.sub(r"\s+", " ", str(text or "").lower()).strip()


def rank_of(top_pages, page):
    try:
        return top_pages.index(page) + 1
    except ValueError:
        return 31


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


def auc(score, y):
    order = np.argsort(score)
    y = np.asarray(y)[order]
    pos = int(y.sum())
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        return None
    ranks = np.arange(1, len(y) + 1)
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def main():
    entries = json.load(open(TOPPAGES))["entries"]
    by_key = {(e["doc_id"], e["question"]): e["top_pages"] for e in entries.values()}
    rows = []
    for name in ("e49_lookup_large.json", "e53_semantic_large.json"):
        data = json.load(open(OUT / name))["rows"]
        for row in data:
            doc, q = doc_of(row), row["question"]
            top = by_key.get((doc, q))
            if not top:
                continue
            stem = doc[:-4] if doc.lower().endswith(".pdf") else doc
            pages = sorted(PAGES.glob(f"{stem}/page_*.png"))
            if not pages:
                continue
            n_doc = len(pages)
            base = str(row.get("base_answer"))
            task = row.get("task", "lookup")
            answer_len = len(base.split())
            numeric = 1.0 if re.fullmatch(r"[-+]?[\d.,%]+", base.strip()) else 0.0
            # Drop conditions.
            for cname, cond in row["conditions"].items():
                if not cname.startswith("drop_"):
                    continue
                page = [p for p in cond["pages"] if p not in row["gold_pages"]]
                # The dropped page is the gold page absent from the condition.
                missing = [p for p in row["gold_pages"] if p not in cond["pages"]]
                if not missing:
                    continue
                page = missing[0]
                changed = cname in row["drop_changes"]
                rows.append({"doc": doc, "qid": q, "task": task,
                             "op": "drop", "page": page, "n_doc": n_doc,
                             "rank": rank_of(top, page), "answer_len": answer_len,
                             "numeric": numeric, "gold": 1,
                             "changed": int(changed)})
            # Add condition.
            if "add_distractor" in row["conditions"]:
                cond = row["conditions"]["add_distractor"]
                added = [p for p in cond["pages"] if p not in row["gold_pages"]]
                if added:
                    page = added[-1]
                    rows.append({"doc": doc, "qid": q, "task": task,
                                 "op": "add", "page": page, "n_doc": n_doc,
                                 "rank": rank_of(top, page), "answer_len": answer_len,
                                 "numeric": numeric, "gold": 0,
                                 "changed": int(row["add_changes"])})
    # Features (no gold identity, no base correctness).
    for r in rows:
        r["x"] = [
            1.0 / r["rank"], 1.0 / r["n_doc"], r["page"] / max(1, r["n_doc"]),
            1.0 if r["op"] == "add" else 0.0, r["answer_len"] / 10.0,
            r["numeric"], 1.0 if r["rank"] <= 5 else 0.0,
            1.0 if r["rank"] <= 10 else 0.0,
        ] + [1.0 if r["task"] == t else 0.0 for t in TASKS]
    docs = sorted({r["doc"] for r in rows})
    y = np.array([r["changed"] for r in rows])
    pred = np.zeros(len(rows))
    for doc in docs:
        train = [i for i, r in enumerate(rows) if r["doc"] != doc]
        test = [i for i, r in enumerate(rows) if r["doc"] == doc]
        if not test or len(train) < 20:
            continue
        ytr = y[train]
        if ytr.sum() == 0 or ytr.sum() == len(ytr):
            continue
        Xtr = np.array([rows[i]["x"] for i in train])
        model = fit_logistic(Xtr, ytr)
        pred[test] = predict(model, np.array([rows[i]["x"] for i in test]))
    result = {
        "n": len(rows),
        "questions": len({r["qid"] for r in rows}),
        "documents": len(docs),
        "changed_rate": round(float(y.mean()), 4),
        "gold_rate": round(float(np.mean([r["gold"] for r in rows])), 4),
        "auc_learned": round(auc(pred, y), 4),
        "auc_colpali_rank": round(auc(np.array([-r["rank"] for r in rows]), y), 4),
        "auc_gold_indicator": round(auc(np.array([r["gold"] for r in rows]), y), 4),
        "auc_task_only": round(auc(np.array([TASKS.index(r["task"]) for r in rows]), y), 4),
    }
    # Top-k capture of changed operations vs ColPali rank.
    result["by_op"] = {}
    for op in ("drop", "add"):
        sub = [i for i, r in enumerate(rows) if r["op"] == op]
        if sub:
            result["by_op"][op] = {
                "n": len(sub),
                "changed_rate": round(float(y[sub].mean()), 4),
                "auc_learned": round(auc(pred[sub], y[sub]), 4),
                "auc_rank": round(auc(np.array([-rows[i]["rank"] for i in sub]),
                                     y[sub]), 4),
            }
    (OUT / "e56_page_influence_predictor.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()