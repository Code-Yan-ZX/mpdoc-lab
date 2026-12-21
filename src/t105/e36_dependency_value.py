"""T105 E36: cross-column dependency predicts which unread cell is pivotal.

E35 showed that for order statistics a *sound* content-free decision-value test cannot
prune: every unobserved cell could be the extremum, so V=necessity and an oracle bound
still keeps 86% of cells. This experiment asks whether the table's **dependency
structure** gives a non-sound but empirically useful ranking:

  an unread target cell's likely magnitude is predicted from the other columns of the
  same row (a row whose other cells are high is more likely to hold the maximum).

For every natural order-statistic question we hide the target column entirely, build
row features from the *other* columns (observed), and rank rows by the predicted
probability of being the argmax / in the top-2. Evaluation is leave-one-document-out.
No target value is used as a feature.

Controls:
  * row position only          (layout prior)
  * other-column z statistics  (dependency signal)
  * both
  * random ranking

Outputs: research/results/T105/e36_dependency_value.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, ".")
from src.t105.common import parse_number  # noqa: E402
from src.t105.e23_gold_grid import STOP, header_score, tables_for, toks  # noqa: E402

ROOT = Path("research/results/T104")
OUT = Path("research/results/T105")

TOTAL_HINTS = ("total", "sum", "overall", "all", "combined", "aggregate")


def normalized(text):
    return str(text or "").strip().lower()


def row_features(row, ci, header_row, values_by_col, col_stats, n_rows, n_cols, question):
    """Features for one body row with the target column hidden."""
    zs = []
    for j in range(n_cols):
        if j == ci:
            continue
        value = values_by_col.get(j, {}).get(id(row))
        if value is None:
            continue
        mean, std = col_stats.get(j, (None, None))
        if mean is None or std < 1e-9:
            continue
        zs.append((value - mean) / std)
    label = ""
    for cell in row:
        text = str(cell or "").strip()
        if text and parse_number(text) is None:
            label = text
            break
    q = toks(question)
    lt = toks(label)
    overlap = len(lt & q) / len(lt) if lt else 0.0
    n_numeric = sum(1 for j in range(n_cols) if j != ci
                    and values_by_col.get(j, {}).get(id(row)) is not None)
    return [
        1.0 if n_rows > 1 else 0.0,
        overlap,
        1.0 if normalized(label) else 0.0,
        n_numeric / max(1, n_cols - 1),
        float(np.mean(zs)) if zs else 0.0,
        float(np.max(zs)) if zs else 0.0,
        float(np.min(zs)) if zs else 0.0,
        float(np.sum(zs)) if zs else 0.0,
        float(np.std(zs)) if len(zs) > 1 else 0.0,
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


def build_questions():
    rows = json.load(open(ROOT / "pubtables_extremes.json"))
    questions = []
    for item in rows:
        doc = item["qid"].split("__")[0]
        best = None
        for table in tables_for(doc):
            grid = table.get("grid_con") or []
            if len(grid) < 3:
                continue
            header = grid[0]
            scored = [(header_score(str(cell), item["question"]), j)
                      for j, cell in enumerate(header)]
            score, ci = max(scored, default=(0.0, None))
            if ci is None or score < 0.5:
                continue
            numeric = []
            for row in grid[1:]:
                if ci < len(row):
                    value = parse_number(row[ci])
                    if value is not None:
                        numeric.append(value)
            if len(numeric) < 4:
                continue
            if best is None or score > best[0]:
                best = (score, table, ci, numeric)
        if best is None:
            continue
        _, table, ci, numeric = best
        grid = table["grid_con"]
        header_row = grid[0]
        n_rows = len(grid) - 1
        n_cols = max(len(r) for r in grid)
        values_by_col = {}
        col_stats = {}
        for j in range(n_cols):
            vals = {}
            for ri, row in enumerate(grid[1:]):
                if j < len(row):
                    value = parse_number(row[j])
                    if value is not None:
                        vals[ri] = value
            values_by_col[j] = vals
            array = np.array(list(vals.values()), dtype=float)
            col_stats[j] = (float(array.mean()), float(array.std())) if len(array) else (None, None)
        # Re-key values_by_col by row index for direct lookup.
        target = []
        for ri, row in enumerate(grid[1:]):
            value = parse_number(row[ci]) if ci < len(row) else None
            if value is None:
                continue
            feats = row_features(row, ci, header_row, {}, col_stats, n_rows, n_cols,
                                 item["question"])
            # Fill dependency features with row-index lookup.
            zs = []
            n_numeric = 0
            for j in range(n_cols):
                if j == ci:
                    continue
                other = values_by_col[j].get(ri)
                if other is None:
                    continue
                n_numeric += 1
                mean, std = col_stats[j]
                if mean is not None and std and std > 1e-9:
                    zs.append((other - mean) / std)
            label = ""
            for cell in row:
                text = str(cell or "").strip()
                if text and parse_number(text) is None:
                    label = text
                    break
            q = toks(item["question"])
            lt = toks(label)
            feats[2] = 1.0 if normalized(label) else 0.0
            feats[3] = n_numeric / max(1, n_cols - 1)
            feats[4] = float(np.mean(zs)) if zs else 0.0
            feats[5] = float(np.max(zs)) if zs else 0.0
            feats[6] = float(np.min(zs)) if zs else 0.0
            feats[7] = float(np.sum(zs)) if zs else 0.0
            feats[8] = float(np.std(zs)) if len(zs) > 1 else 0.0
            feats[1] = len(lt & q) / len(lt) if lt else 0.0
            feats[0] = ri / max(1, n_rows - 1)
            target.append((ri, value, feats, label))
        values = [t[1] for t in target]
        ordered = sorted(values, reverse=True)
        for ri, value, feats, label in target:
            questions.append({
                "qid": item["qid"], "doc": doc, "op": item.get("op"),
                "row": ri, "value": value, "features": feats, "label": label,
                "is_max": int(value == ordered[0]),
                "in_top2": int(value >= ordered[min(1, len(ordered) - 1)]),
                "n_rows": len(target),
                "header": str(header_row[ci]) if ci < len(header_row) else "",
                "ci": ci, "n_cols": n_cols,
            })
    return questions


FEATURE_SETS = {
    "position": [0],
    "dependency": [1, 2, 3, 4, 5, 6, 7, 8],
    "both": list(range(9)),
}


def run():
    questions = build_questions()
    docs = sorted({q["doc"] for q in questions})
    out = {"questions": len({q["qid"] for q in questions}),
           "documents": len(docs), "rows": len(questions), "folds": {}}
    for target in ("is_max", "in_top2"):
        per_doc = {doc: {**{name: [] for name in FEATURE_SETS}, "y": [], "n": 0}
                   for doc in docs}
        for q in questions:
            per_doc[q["doc"]]["y"].append(q[target])
        for doc in docs:
            train = [q for q in questions if q["doc"] != doc]
            test = [q for q in questions if q["doc"] == doc]
            if not test or not train:
                continue
            Xtr = np.array([q["features"] for q in train], dtype=float)
            ytr = np.array([q[target] for q in train], dtype=float)
            if ytr.sum() == 0 or ytr.sum() == len(ytr):
                continue
            model = fit_logistic(Xtr, ytr)
            for name, idx in FEATURE_SETS.items():
                model_f = fit_logistic(Xtr[:, idx], ytr)
                p = predict(model_f, np.array([q["features"] for q in test], dtype=float)[:, idx])
                per_doc[doc][name].extend(p.tolist())
                if name == "both":
                    per_doc[doc]["y"] = [q[target] for q in test]
                per_doc[doc]["n"] += len(test)
        scores = {name: [] for name in FEATURE_SETS}
        ys = []
        for doc in docs:
            if not per_doc[doc]["both"]:
                continue
            ys.extend(per_doc[doc]["y"])
            for name in FEATURE_SETS:
                scores[name].extend(per_doc[doc][name])
        out["folds"][target] = {
            name: {"auc": round(auc(np.array(scores[name]), np.array(ys)), 4)}
            for name in FEATURE_SETS
        }
        out["folds"][target]["n"] = len(ys)
        out["folds"][target]["positive_rate"] = round(float(np.mean(ys)), 4)

    # Acquisition: rank rows within each question by the both-feature model
    # (leave-one-document-out), then measure the rank of the true extremum.
    for target in ("is_max", "in_top2"):
        ranks = []
        for doc in docs:
            train = [q for q in questions if q["doc"] != doc]
            test_qids = sorted({q["qid"] for q in questions if q["doc"] == doc})
            if not train:
                continue
            Xtr = np.array([q["features"] for q in train], dtype=float)
            ytr = np.array([q[target] for q in train], dtype=float)
            if ytr.sum() == 0 or ytr.sum() == len(ytr):
                continue
            model = fit_logistic(Xtr, ytr)
            for qid in test_qids:
                rows = [q for q in questions if q["qid"] == qid]
                X = np.array([q["features"] for q in rows], dtype=float)
                p = predict(model, X)
                order = np.argsort(-p)
                positives = {i for i, q in enumerate(rows) if q[target]}
                first = next((k for k, i in enumerate(order) if i in positives), None)
                ranks.append({"qid": qid, "n": len(rows), "first": first,
                              "frac": (first + 1) / len(rows) if first is not None else 1.0})
        vals = [r["frac"] for r in ranks if r["n"] > 0]
        out["folds"][target]["acquisition"] = {
            "questions": len(vals),
            "mean_rank_fraction": round(float(np.mean(vals)), 4) if vals else None,
            "random_expected_rank_fraction": 0.5,
            "random_first_draw_probability": round(float(np.mean(
                [1 / r["n"] for r in ranks if r["n"] > 0])), 4) if ranks else None,
        }
    (OUT / "e36_dependency_value.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    run()