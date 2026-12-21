"""T105 E63: cheap page-text features for page-level decision value.

E56's feature predictor used ColPali rank, position, operation and task; it did not beat
rank within an operation. This experiment adds **cheap page-text features** (question-page
token overlap, page length, numeric/table words) from the native text layer, available before
a full high-resolution read. Does text-aware influence prediction beat ColPali rank?

Same 151 counterfactual operations as E56 (E49/E53 drop/add pages). Leave-one-document-out.

Outputs: research/results/T105/e63_text_influence.json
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
TOPPAGES = Path("/home/yzx/doct/artifacts/data/MMLongBench/query_top_pages/top_pages_k30_full.json")
TEXT = Path("research/results/T104/page_text.jsonl")
TASKS = ("lookup", "count", "enumerate", "compare", "derive")
STOP = set("the a an of in on for to and or is are was were what which how many much "
           "according table column row value values total all under across".split())


def toks(text):
    return {w for w in re.findall(r"[a-z0-9]+", str(text).lower())
            if len(w) > 1 and w not in STOP}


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
    text = {}
    for line in open(TEXT):
        r = json.loads(line)
        text.setdefault(r["doc_id"], {})[int(r["page"])] = r["text"]
    rows = []
    for name in ("e49_lookup_large.json", "e53_semantic_large.json"):
        for row in json.load(open(OUT / name))["rows"]:
            doc, q = row.get("doc") or row.get("doc_id"), row["question"]
            top = by_key.get((doc, q))
            pages_text = text.get(doc)
            if not top or not pages_text:
                continue
            base = str(row.get("base_answer"))
            task = row.get("task", "lookup")
            qt = toks(q)
            def feat(page, op, changed):
                pt = toks(pages_text.get(page, ""))
                inter = len(qt & pt)
                return [
                    1.0 / (top.index(page) + 1) if page in top else 1.0 / 31,
                    1.0 if page in top[:5] else 0.0,
                    1.0 if page in top[:10] else 0.0,
                    page / max(1, max(pages_text)),
                    1.0 if op == "add" else 0.0,
                    len(base.split()) / 10.0,
                    1.0 if re.fullmatch(r"[-+]?[\d.,%]+", base.strip()) else 0.0,
                    inter / max(1, len(qt)),
                    inter / max(1, len(pt)),
                    len(pt) / 100.0,
                    len(re.findall(r"\d", pages_text.get(page, ""))) / 50.0,
                    1.0 if re.search(r"table|figure|appendix", pages_text.get(page, "").lower())
                    else 0.0,
                ] + [1.0 if task == t else 0.0 for t in TASKS]
            for cname, cond in row["conditions"].items():
                if cname.startswith("drop_"):
                    missing = [p for p in row["gold_pages"] if p not in cond["pages"]]
                    if missing:
                        rows.append({"doc": doc, "task": task, "op": "drop",
                                     "page": missing[0],
                                     "changed": int(cname in row["drop_changes"]),
                                     "x": feat(missing[0], "drop", cname in row["drop_changes"])})
                elif cname == "add_distractor":
                    added = [p for p in cond["pages"] if p not in row["gold_pages"]]
                    if added:
                        rows.append({"doc": doc, "task": task, "op": "add", "page": added[-1],
                                     "changed": int(row["add_changes"]),
                                     "x": feat(added[-1], "add", row["add_changes"])})
    y = np.array([r["changed"] for r in rows])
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
        model = fit_logistic(np.array([rows[i]["x"] for i in train]), ytr)
        pred[test] = predict(model, np.array([rows[i]["x"] for i in test]))
    result = {
        "n": len(rows),
        "documents": len(docs),
        "changed_rate": round(float(y.mean()), 4),
        "auc_text_learned": round(auc(pred, y), 4),
        "auc_colpali_rank": round(auc(np.array(
            [-(1.0 / r["x"][0]) for r in rows]), y), 4),
        "by_op": {},
    }
    for op in ("drop", "add"):
        sub = [i for i, r in enumerate(rows) if r["op"] == op]
        result["by_op"][op] = {
            "n": len(sub),
            "changed_rate": round(float(y[sub].mean()), 4),
            "auc_text_learned": round(auc(pred[sub], y[sub]), 4),
            "auc_rank": round(auc(np.array([-(1.0 / rows[i]["x"][0]) for i in sub]),
                                          y[sub]), 4),
        }
    (OUT / "e63_text_influence.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()