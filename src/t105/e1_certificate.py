"""T105 E1b: certificates over partially observed columns.

Two objects are compared:

  * sound certificate: claim only when the answer-support / certificate-support is fully
    observed (distribution-free, coverage-limited);
  * risk-controlled certificate: a per-operation model predicts the probability that the
    answer would change if the unobserved cells were revealed; claim when p <= delta.
    Features are computed from observed values and the known row scope, never from the
    hidden values.

The oracle (claim iff the answer actually did not change) bounds what any content-free
certificate can achieve. The report is a coverage-risk frontier, not a single accuracy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from src.t105.common import (  # noqa: E402
    OPS,
    delete_mask,
    execute,
    instantiate,
    iter_instances,
    same_answer,
    stable_seed,
)

OUT = Path("research/results/T105")
RATES = (0.0, 0.05, 0.1, 0.2, 0.35, 0.5)
MASKS = 3
DELTAS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
MAX_EXAMPLES_PER_OP = 24000


def doc_split(doc: str) -> str:
    return "dev" if int(hashlib.sha256(doc.encode()).hexdigest()[:8], 16) % 2 == 0 else "test"


def features(op, inst, query, observed):
    vals = list(observed.values())
    n_obs = len(vals)
    n_full = len(inst.values)
    miss = 1.0 - n_obs / n_full if n_full else 1.0
    if vals:
        arr = np.asarray(vals, dtype=np.float64)
        mx, mn, mean, std = arr.max(), arr.min(), arr.mean(), arr.std()
        ordered = np.sort(arr)
        second = ordered[-2] if len(ordered) > 1 else mx
        gap = (mx - second) / max(std, 1e-9)
        max_z = (mx - mean) / max(std, 1e-9)
        frac_above = float(np.mean(arr > mean))
    else:
        mx = mn = mean = std = second = gap = max_z = frac_above = 0.0
    support_missing = float(any(row not in observed for row in query.support))
    if op in {"filtered_count", "filtered_mean"} and vals:
        qual = float(np.mean(np.asarray(vals) > query.threshold))
    else:
        qual = 0.0
    return [
        miss, n_obs, n_full, support_missing, mx, mn, mean, std,
        gap, max_z, frac_above, qual,
    ]


FEATURE_NAMES = ["miss", "n_obs", "n_full", "support_missing", "obs_max", "obs_min",
                 "obs_mean", "obs_std", "gap", "max_z", "frac_above", "qual"]


def collect(limit=None, min_values=8):
    examples = defaultdict(list)  # op -> list of (features, label, doc)
    started = time.time()
    n_inst = 0
    for inst in iter_instances(min_values=min_values):
        if limit is not None and n_inst >= limit:
            break
        n_inst += 1
        split = doc_split(inst.doc_id)
        for op in OPS:
            try:
                query = instantiate(inst, op)
            except Exception:
                continue
            if query.gold is None:
                continue
            for rate in RATES:
                for mask in range(MASKS):
                    rng = random.Random(stable_seed(inst.iid, op, rate, mask, "cert"))
                    observed = delete_mask(inst, rate, rng)
                    answer, status = execute(query, observed)
                    changed = int(status != "ok" or not same_answer(answer, query.gold))
                    x = features(op, inst, query, observed)
                    examples[op].append((x, changed, inst.doc_id, split))
        if n_inst % 1000 == 0:
            print(f"cert instances={n_inst} elapsed={time.time()-started:.1f}s", flush=True)
    # Cap examples per op, stratified by split.
    capped = {}
    rng = random.Random(0)
    for op, rows in examples.items():
        if len(rows) > MAX_EXAMPLES_PER_OP:
            rows = rng.sample(rows, MAX_EXAMPLES_PER_OP)
        capped[op] = rows
    return capped, n_inst, time.time() - started


def fit_logistic(X, y, l2=1e-3):
    """Standardized L2 logistic regression via L-BFGS (scipy)."""
    from scipy.optimize import minimize
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-9] = 1.0
    Z = (X - mean) / std
    Z = np.hstack([np.ones((len(Z), 1)), Z])

    def objective(w):
        z = np.clip(Z @ w, -40, 40)
        p = 1.0 / (1.0 + np.exp(-z))
        nll = -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))
        nll += 0.5 * l2 * np.sum(w[1:] ** 2)
        grad = Z.T @ (p - y) / len(y) + l2 * np.r_[0.0, w[1:]]
        return nll, grad

    w0 = np.zeros(Z.shape[1])
    w0[0] = np.log((y.mean() + 1e-6) / (1 - y.mean() + 1e-6))
    result = minimize(objective, w0, jac=True, method="L-BFGS-B",
                      options={"maxiter": 2000, "ftol": 1e-10})
    return {"mean": mean, "std": std, "w": result.x}


def platt(p, y, l2=1e-4):
    """Fit a 1-D Platt calibration on held-out dev predictions."""
    logit = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    model = fit_logistic(logit.reshape(-1, 1), y, l2=l2)
    return model


def apply_platt(model, p):
    logit = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    return predict(model, logit.reshape(-1, 1))


def predict(model, X):
    Z = (X - model["mean"]) / model["std"]
    Z = np.hstack([np.ones((len(Z), 1)), Z])
    return 1.0 / (1.0 + np.exp(-np.clip(Z @ model["w"], -40, 40)))


def bootstrap_ci(rows, draws=1000, seed=0):
    """rows: list of (doc, claimed, changed). Cluster bootstrap over docs."""
    if not rows:
        return None
    by_doc = defaultdict(lambda: [0, 0])
    for doc, claimed, changed in rows:
        by_doc[doc][0] += claimed
        by_doc[doc][1] += changed
    docs = sorted(by_doc)
    claimed = np.array([by_doc[d][0] for d in docs], dtype=float)
    changed = np.array([by_doc[d][1] for d in docs], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(docs), size=(draws, len(docs)))
    c = claimed[idx].sum(axis=1)
    r = changed[idx].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        risk = np.where(c > 0, r / np.maximum(c, 1), np.nan)
    risk = risk[~np.isnan(risk)]
    if not len(risk):
        return None
    return [round(float(np.quantile(risk, 0.025)) * 100, 3),
            round(float(np.quantile(risk, 0.975)) * 100, 3)]


def is_sound(op, x):
    """Distribution-free support certificate for the observed state."""
    support_complete = x[3] == 0.0
    no_missing = x[0] == 0.0
    if op in {"lookup", "diff", "ratio", "compare"}:
        return support_complete
    return no_missing


def evaluate(rows, delta):
    claimed_rows = [(doc, 1, changed) for x, changed, doc, split, p in rows
                    if split == "test" and p <= delta]
    total_test = sum(1 for *_, split, _ in rows if split == "test")
    claimed = len(claimed_rows)
    changed = sum(ch for _, _, ch in claimed_rows)
    return {
        "delta": delta,
        "coverage": round(claimed / total_test, 4) if total_test else None,
        "risk": round(changed / claimed, 4) if claimed else None,
        "risk_ci95": bootstrap_ci(claimed_rows),
        "claimed": claimed,
        "test_n": total_test,
    }


def run(limit=None, min_values=8):
    OUT.mkdir(parents=True, exist_ok=True)
    examples, n_inst, elapsed = collect(limit=limit, min_values=min_values)
    result = {"experiment": "T105 E1b certificates", "instances": n_inst,
              "elapsed_sec": round(elapsed, 1), "rates": list(RATES), "masks": MASKS,
              "deltas": list(DELTAS), "by_operation": {}, "pooled_op_aware": {}, "pooled_op_blind": {}}
    pooled_rows = []
    overall_rows = {d: [] for d in DELTAS}
    overall_n = 0
    overall_sound = [0, 0]  # claimed, changed
    for op in OPS:
        rows = examples.get(op, [])
        if not rows:
            continue
        dev = [r for r in rows if r[3] == "dev"]
        test = [r for r in rows if r[3] == "test"]
        if len(dev) < 200 or len(test) < 200:
            continue
        dev_fit = [r for r in dev if doc_split(r[2] + "#fit") == "dev"]
        dev_cal = [r for r in dev if doc_split(r[2] + "#fit") == "test"]
        if len(dev_fit) < 100 or len(dev_cal) < 100:
            dev_fit, dev_cal = dev[: len(dev) // 2], dev[len(dev) // 2:]
        X_fit = np.asarray([r[0] for r in dev_fit], dtype=np.float64)
        y_fit = np.asarray([r[1] for r in dev_fit], dtype=np.float64)
        model = fit_logistic(X_fit, y_fit)
        X_cal = np.asarray([r[0] for r in dev_cal], dtype=np.float64)
        y_cal = np.asarray([r[1] for r in dev_cal], dtype=np.float64)
        cal = platt(predict(model, X_cal), y_cal)
        X_test = np.asarray([r[0] for r in test], dtype=np.float64)
        p_test = apply_platt(cal, predict(model, X_test))
        scored = [(r[0], r[1], r[2], "test", 0.0 if is_sound(op, r[0]) else float(p))
                  for r, p in zip(test, p_test)]
        # Baselines on the same test examples.
        base = {}
        base["always"] = {"coverage": 1.0,
                          "risk": round(float(np.mean([r[1] for r in test])), 4)}
        oracle_claimed = [r for r in test if r[1] == 0]
        base["oracle"] = {"coverage": round(len(oracle_claimed) / len(test), 4),
                          "risk": 0.0}
        # Sound certificate: lookup/diff/ratio/compare need support observed; all
        # others need no missing cells at all.
        sound = [r for r in test if is_sound(op, r[0])]
        base["sound"] = {
            "coverage": round(len(sound) / len(test), 4),
            "risk": round(float(np.mean([r[1] for r in sound])), 4) if sound else None,
        }
        curve = [evaluate(scored, d) for d in DELTAS]
        overall_n += len(test)
        overall_sound[0] += len(sound)
        overall_sound[1] += sum(r[1] for r in sound)
        for delta in DELTAS:
            for x, changed, doc, split, p in scored:
                if p <= delta:
                    overall_rows[delta].append((doc, 1, changed))
        # Risk at fixed coverage bins, for comparability.
        order = np.argsort(p_test)
        risk_cov = []
        for frac in (0.1, 0.2, 0.35, 0.5, 0.75, 1.0):
            k = max(1, int(frac * len(order)))
            chosen = [test[i] for i in order[:k]]
            risk_cov.append({"coverage": frac,
                             "risk": round(float(np.mean([r[1] for r in chosen])), 4)})
        result["by_operation"][op] = {
            "n_dev": len(dev), "n_test": len(test),
            "base_rate": round(float(np.mean([r[1] for r in test])), 4),
            "baselines": base, "curve": curve, "risk_at_coverage": risk_cov,
            "weights": {name: round(float(w), 4) for name, w in
                        zip(["bias"] + FEATURE_NAMES, model["w"])},
        }
        pooled_rows.append((op, scored))

    result["overall"] = {
        "n_test": overall_n,
        "sound": {"coverage": round(overall_sound[0] / overall_n, 4) if overall_n else None,
                  "risk": round(overall_sound[1] / overall_sound[0], 4) if overall_sound[0] else None},
        "curve": [
            {"delta": delta,
             "coverage": round(len(overall_rows[delta]) / overall_n, 4) if overall_n else None,
             "risk": round(sum(ch for _, _, ch in overall_rows[delta]) / len(overall_rows[delta]), 4)
                     if overall_rows[delta] else None,
             "risk_ci95": bootstrap_ci(overall_rows[delta]),
             "claimed": len(overall_rows[delta]), "test_n": overall_n}
            for delta in DELTAS
        ],
    }

    # Pooled certificate: one model with operation one-hot, to test operation-awareness.
    if pooled_rows:
        ops_present = sorted({op for op, _ in pooled_rows})
        # Rebuild dev/test from the original rows to avoid duplicated scoring.
        dev2, test2 = [], []
        for op in ops_present:
            for r in examples.get(op, []):
                x2 = list(r[0]) + [1.0 if op == o else 0.0 for o in ops_present]
                (dev2 if r[3] == "dev" else test2).append((x2, r[1], r[2], r[3]))
        if len(dev2) > 200 and len(test2) > 200:
            def pooled_curve(use_op):
                def prep(rows):
                    return np.asarray(
                        [r[0] if use_op else r[0][:-len(ops_present)] for r in rows],
                        dtype=np.float64)
                model = fit_logistic(prep(dev2), np.asarray([r[1] for r in dev2], dtype=np.float64))
                p_test = predict(model, prep(test2))
                scored = [(r[0], r[1], r[2], "test",
                           0.0 if is_sound(ops_present[int(np.argmax(r[0][-len(ops_present):]))], r[0])
                           else float(p))
                          for r, p in zip(test2, p_test)]
                return [evaluate(scored, d) for d in DELTAS]

            result["pooled_op_aware"] = {
                "n_dev": len(dev2), "n_test": len(test2),
                "base_rate": round(float(np.mean([r[1] for r in test2])), 4),
                "curve": pooled_curve(True),
            }
            result["pooled_op_blind"] = {
                "n_dev": len(dev2), "n_test": len(test2),
                "base_rate": round(float(np.mean([r[1] for r in test2])), 4),
                "curve": pooled_curve(False),
            }
    (OUT / "e1_certificate.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({op: {"base_rate": v["base_rate"], "baselines": v["baselines"],
                           "coverage_at_delta": {str(c["delta"]): c["coverage"] for c in v["curve"]},
                           "risk_at_delta": {str(c["delta"]): c["risk"] for c in v["curve"]}}
                      for op, v in result["by_operation"].items()}, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--min-values", type=int, default=8)
    args = parser.parse_args()
    run(limit=args.limit, min_values=args.min_values)


if __name__ == "__main__":
    main()