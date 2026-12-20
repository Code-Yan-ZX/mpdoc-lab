"""T105 E5: calibrated answer intervals under partial evidence.

Instead of answering or abstaining, return an interval that contains the gold answer with
a calibrated probability. For each operation we use split conformal prediction on a
document-disjoint calibration set:

    score = signed error / scale        (one-sided if the sign is stable, else |error|)
    interval = observed answer +/- q * scale

We compare pooled, per-operation, and per-operation x missing-fraction Mondrian
calibration. Metrics are coverage (target 1-alpha), mean relative width, and the fraction
of answers whose interval is narrower than a tolerance (a usable answer).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from collections import defaultdict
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
RATES = (0.05, 0.1, 0.2, 0.35, 0.5)
MASKS = 2
ALPHAS = (0.05, 0.1, 0.2)
TOLERANCES = (0.01, 0.05, 0.1, 0.2)
NUMERIC_OPS = ("max", "top2diff", "sum", "mean", "count",
               "filtered_count", "filtered_mean")
MAX_EXAMPLES_PER_OP = 40000


def doc_split(doc: str) -> str:
    return "cal" if int(hashlib.sha256(doc.encode()).hexdigest()[:8], 16) % 2 == 0 else "test"


def miss_bin(miss: float) -> str:
    if miss == 0:
        return "0"
    if miss <= 0.1:
        return "(0,.1]"
    if miss <= 0.2:
        return "(.1,.2]"
    if miss <= 0.35:
        return "(.2,.35]"
    return "(.35,1]"


def collect(limit=None, min_values=8):
    rows = defaultdict(list)
    n_inst = 0
    started = time.time()
    for inst in iter_instances(min_values=min_values):
        if limit is not None and n_inst >= limit:
            break
        n_inst += 1
        split = doc_split(inst.doc_id)
        for op in NUMERIC_OPS:
            try:
                query = instantiate(inst, op)
            except Exception:
                continue
            if query.gold is None or not isinstance(query.gold, (int, float)):
                continue
            for rate in RATES:
                for mask in range(MASKS):
                    rng = random.Random(stable_seed(inst.iid, op, rate, mask, "int"))
                    observed = delete_mask(inst, rate, rng)
                    answer, status = execute(query, observed)
                    if status != "ok":
                        # The observed answer is undefined; keep the example but mark it.
                        rows[op].append({
                            "doc": inst.doc_id, "split": split, "rate": rate,
                            "miss": 1.0 - len(observed) / len(inst.values),
                            "obs": None, "gold": float(query.gold), "exact": 0,
                            "support_ok": all(r in observed for r in query.support),
                            "scale": max(1.0, abs(float(query.gold))),
                            "n_missing": len(inst.values) - len(observed),
                            "n_full": len(inst.values),
                        })
                        continue
                    obs_vals = list(observed.values())
                    spread = (max(obs_vals) - min(obs_vals)) if obs_vals else 0.0
                    std = float(np.std(obs_vals)) if obs_vals else 0.0
                    scale = (1.0 if op in ("count", "filtered_count")
                             else max(1.0, abs(float(answer)), std, spread))
                    rows[op].append({
                        "doc": inst.doc_id, "split": split, "rate": rate,
                        "miss": 1.0 - len(observed) / len(inst.values),
                        "obs": float(answer), "gold": float(query.gold),
                        "exact": int(same_answer(answer, query.gold)),
                        "support_ok": all(r in observed for r in query.support),
                        "scale": scale,
                        "n_missing": len(inst.values) - len(observed),
                        "n_full": len(inst.values),
                    })
        if n_inst % 1000 == 0:
            print(f"interval instances={n_inst} elapsed={time.time()-started:.1f}s", flush=True)
    capped = {}
    rng = random.Random(0)
    for op, items in rows.items():
        if len(items) > MAX_EXAMPLES_PER_OP:
            items = rng.sample(items, MAX_EXAMPLES_PER_OP)
        capped[op] = items
    return capped, n_inst, time.time() - started


def conformal_quantile(scores, alpha):
    """Finite-sample split-conformal quantile."""
    if not scores:
        return None
    scores = sorted(scores)
    n = len(scores)
    k = min(n - 1, int(math.ceil((n + 1) * (1 - alpha))) - 1)
    return scores[max(0, k)]


def signed_scores(items, strict=False):
    """Return (sign, scores) where sign is +1/-1/0 for one/two-sided intervals.

    strict=True requires every dev error to share a sign before using a one-sided
    interval; this avoids under-coverage from a small opposite-sign tail.
    """
    errors = [it["gold"] - it["obs"] for it in items if it["obs"] is not None]
    if not errors:
        return 0, []
    pos = sum(1 for e in errors if e >= 0) / len(errors)
    def score(it, direction):
        e = it["gold"] - it["obs"]
        denom = max(1.0, it.get("scale", abs(it["obs"])))
        if direction > 0:
            return max(0.0, e) / denom
        if direction < 0:
            return max(0.0, -e) / denom
        return abs(e) / denom

    hi = 1.0 if strict else 0.95
    lo = 0.0 if strict else 0.05
    if pos >= hi:
        return 1, [score(it, 1) for it in items if it["obs"] is not None]
    if pos <= lo:
        return -1, [score(it, -1) for it in items if it["obs"] is not None]
    return 0, [score(it, 0) for it in items if it["obs"] is not None]


def interval(item, sign, q):
    if item["obs"] is None:
        return None
    scale = max(1.0, item.get("scale", abs(item["obs"])))
    if sign > 0:
        return (item["obs"], item["obs"] + q * scale)
    if sign < 0:
        return (item["obs"] - q * scale, item["obs"])
    return (item["obs"] - q * scale, item["obs"] + q * scale)


def evaluate_interval(items, sign, q):
    covered = 0
    widths_scale, widths_gold = [], []
    tol_hits = {t: 0 for t in TOLERANCES}
    n = 0
    for it in items:
        if it["obs"] is None:
            continue
        lo_hi = interval(it, sign, q)
        if lo_hi is None:
            continue
        lo, hi = lo_hi
        n += 1
        gold = it["gold"]
        covered += int(lo - 1e-9 <= gold <= hi + 1e-9)
        width = hi - lo
        w_scale = width / max(1.0, it.get("scale", abs(gold)))
        widths_scale.append(w_scale)
        w_gold = width / max(1.0, abs(gold))
        widths_gold.append(w_gold)
        for t in TOLERANCES:
            if w_scale <= t:
                tol_hits[t] += 1
    by_rate = {}
    for rate in sorted({it["rate"] for it in items if it["obs"] is not None}):
        sub = [it for it in items if it["obs"] is not None and it["rate"] == rate]
        if not sub:
            continue
        cov = sum(1 for it in sub
                  if (lambda lh: lh[0] - 1e-9 <= it["gold"] <= lh[1] + 1e-9)(
                      interval(it, sign, q)))
        by_rate[str(rate)] = {"n": len(sub), "coverage": round(cov / len(sub), 4)}
    return {
        "n": n,
        "coverage": round(covered / n, 4) if n else None,
        "by_rate_coverage": by_rate,
        "mean_rel_width": round(float(np.mean(widths_scale)), 4) if widths_scale else None,
        "mean_rel_width_gold": round(float(np.mean(widths_gold)), 4) if widths_gold else None,
        "usable_at_tol": {str(t): round(tol_hits[t] / n, 4) if n else None
                          for t in TOLERANCES},
    }


def run(limit=None, min_values=8, strict_sign=False, out=None):
    OUT.mkdir(parents=True, exist_ok=True)
    rows, n_inst, elapsed = collect(limit=limit, min_values=min_values)
    result = {"experiment": "T105 E5 calibrated intervals", "instances": n_inst,
              "elapsed_sec": round(elapsed, 1), "rates": list(RATES), "masks": MASKS,
              "alphas": list(ALPHAS), "tolerances": list(TOLERANCES),
              "by_operation": {}, "overall": {}}
    overall_rows = {a: [] for a in ALPHAS}
    overall_point = []
    for op, items in rows.items():
        cal = [it for it in items if it["split"] == "cal"]
        test = [it for it in items if it["split"] == "test"]
        if len(cal) < 200 or len(test) < 200:
            continue
        entry = {"n_cal": len(cal), "n_test": len(test),
                 "base_exact": round(float(np.mean([it["exact"] for it in test])), 4),
                 "abstain_sound": round(float(np.mean(
                     [it["miss"] == 0 and it["obs"] is not None for it in test])), 4)}
        for alpha in ALPHAS:
            sign, scores = signed_scores(cal, strict=strict_sign)
            q = conformal_quantile(scores, alpha)
            pooled = evaluate_interval(test, sign, q) if q is not None else None
            # Mondrian by missing-fraction bin.
            cal_bins = defaultdict(list)
            for it in cal:
                if it["obs"] is not None:
                    cal_bins[miss_bin(it["miss"])].append(it)
            sign_bin, scores_bin = {}, {}
            for b, bitems in cal_bins.items():
                sign_bin[b], scores_bin[b] = signed_scores(bitems, strict=strict_sign)
            m_cover = m_n = 0
            m_widths, m_widths_gold = [], []
            m_tol = {t: 0 for t in TOLERANCES}
            for it in test:
                b = miss_bin(it["miss"])
                if it["obs"] is None or b not in scores_bin:
                    continue
                qb = conformal_quantile(scores_bin[b], alpha)
                if qb is None:
                    continue
                lo, hi = interval(it, sign_bin[b], qb)
                gold = it["gold"]
                m_n += 1
                m_cover += int(lo - 1e-9 <= gold <= hi + 1e-9)
                raw_w = hi - lo
                m_widths.append(raw_w / max(1.0, it.get("scale", abs(gold))))
                w_scale = raw_w / max(1.0, it.get("scale", abs(gold)))
                m_widths_gold.append(raw_w / max(1.0, abs(gold)))
                for t in TOLERANCES:
                    if w_scale <= t:
                        m_tol[t] += 1
            entry[str(alpha)] = {
                "q": round(q, 4) if q is not None else None,
                "sign": sign,
                "pooled": pooled,
                "mondrian": {
                    "n": m_n,
                    "coverage": round(m_cover / m_n, 4) if m_n else None,
                    "mean_rel_width": round(float(np.mean(m_widths)), 4) if m_widths else None,
                    "mean_rel_width_gold": round(float(np.mean(m_widths_gold)), 4)
                    if m_widths_gold else None,
                    "usable_at_tol": {str(t): round(m_tol[t] / m_n, 4) if m_n else None
                                      for t in TOLERANCES},
                },
            }
            # Accumulate overall at alpha=0.1 with the pooled calibration.
            if alpha == 0.1:
                for it in test:
                    if it["obs"] is None:
                        continue
                    lo, hi = interval(it, sign, q)
                    ok = lo - 1e-9 <= it["gold"] <= hi + 1e-9
                    w = (hi - lo) / max(1.0, it.get("scale", abs(it["gold"])))
                    overall_rows[alpha].append((it["doc"], ok, w))
                    overall_point.append((it["doc"], it["exact"]))
        result["by_operation"][op] = entry

    if overall_rows[0.1]:
        docs = sorted({d for d, _, _ in overall_rows[0.1]})
        arr = np.array([(ok, w) for _, ok, w in overall_rows[0.1]])
        result["overall"]["alpha_0.1"] = {
            "n": len(arr),
            "coverage": round(float(arr[:, 0].mean()), 4),
            "mean_rel_width": round(float(arr[:, 1].mean()), 4),
            "point_exact": round(float(np.mean([e for _, e in overall_point])), 4),
        }
    path = Path(out) if out else OUT / "e5_interval.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    compact = {op: {"base_exact": v["base_exact"], "abstain": v["abstain_sound"],
                    "a.1": {"cov": v["0.1"]["pooled"]["coverage"],
                            "width": v["0.1"]["pooled"]["mean_rel_width"],
                            "mond_cov": v["0.1"]["mondrian"]["coverage"],
                            "mond_width": v["0.1"]["mondrian"]["mean_rel_width"]}}
               for op, v in result["by_operation"].items()}
    print(json.dumps(compact, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--min-values", type=int, default=8)
    parser.add_argument("--strict-sign", action="store_true")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()
    run(limit=args.limit, min_values=args.min_values, strict_sign=args.strict_sign,
        out=args.out)


if __name__ == "__main__":
    main()