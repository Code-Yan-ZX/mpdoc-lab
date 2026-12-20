"""T105 E5b: rate-conditional conformal intervals.

E5's pooled intervals under-cover at high deletion rates (sum .63, max .77 at r=.5). The
observed missing count is available at test time; here we calibrate per operation and
missing-count bin instead of a coarse missing-fraction bin, and evaluate coverage by rate.

Bins: 0, 1, 2, 3-4, 5-9, 10+ missing cells. Bins with fewer than 100 calibration examples
fall back to the operation-global quantile.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from src.t105.e5_interval import (  # noqa: E402
    OUT, TOLERANCES, collect, conformal_quantile, interval, signed_scores,
)

ALPHA = 0.1
BINS = ("0", "1", "2", "3-4", "5-9", "10+")


def bin_of(n):
    if n <= 0:
        return "0"
    if n == 1:
        return "1"
    if n == 2:
        return "2"
    if n <= 4:
        return "3-4"
    if n <= 9:
        return "5-9"
    return "10+"


def miss_bin_of(miss):
    if miss <= 0:
        return "m0"
    if miss <= 0.1:
        return "m.1"
    if miss <= 0.25:
        return "m.25"
    if miss <= 0.4:
        return "m.4"
    return "m.6"


def evaluate(items, q_map_pair, q_map_miss, q_map_n, sign_pair, sign_miss, sign_n,
             global_q, global_sign):
    covered = 0
    widths = []
    by_rate = defaultdict(lambda: [0, 0])
    n = 0
    for it in items:
        if it["obs"] is None:
            continue
        nb = bin_of(it["n_missing"])
        mb = miss_bin_of(it["miss"])
        if (mb, nb) in q_map_pair:
            q, sign = q_map_pair[(mb, nb)], sign_pair[(mb, nb)]
        elif mb in q_map_miss:
            q, sign = q_map_miss[mb], sign_miss[mb]
        elif nb in q_map_n:
            q, sign = q_map_n[nb], sign_n[nb]
        else:
            q, sign = global_q, global_sign
        lo, hi = interval(it, sign, q)
        gold = it["gold"]
        ok = lo - 1e-9 <= gold <= hi + 1e-9
        n += 1
        covered += int(ok)
        widths.append((hi - lo) / max(1.0, it["scale"]))
        by_rate[it["rate"]][0] += int(ok)
        by_rate[it["rate"]][1] += 1
    return {
        "n": n,
        "coverage": round(covered / n, 4) if n else None,
        "mean_rel_width": round(float(np.mean(widths)), 4) if widths else None,
        "by_rate": {str(r): round(c / t, 4) for r, (c, t) in sorted(by_rate.items())},
    }


def main():
    rows, n_inst, elapsed = collect()
    result = {"experiment": "T105 E5b rate-conditional conformal", "instances": n_inst,
              "elapsed_sec": round(elapsed, 1), "alpha": ALPHA, "bins": list(BINS),
              "by_operation": {}}
    for op, items in rows.items():
        cal = [it for it in items if it["split"] == "cal"]
        test = [it for it in items if it["split"] == "test"]
        if len(cal) < 200 or len(test) < 200:
            continue
        g_sign, g_scores = signed_scores(cal, strict=True)
        g_q = conformal_quantile(g_scores, ALPHA)
        cal_n, cal_m = defaultdict(list), defaultdict(list)
        for it in cal:
            cal_n[bin_of(it["n_missing"])].append(it)
            cal_m[miss_bin_of(it["miss"])].append(it)
        q_n, s_n, q_m, s_m = {}, {}, {}, {}
        for b, sub in cal_n.items():
            if len(sub) < 100:
                continue
            sig, scores = signed_scores(sub, strict=True)
            q = conformal_quantile(scores, ALPHA)
            if q is not None:
                q_n[b], s_n[b] = q, sig
        for b, sub in cal_m.items():
            if len(sub) < 100:
                continue
            sig, scores = signed_scores(sub, strict=True)
            q = conformal_quantile(scores, ALPHA)
            if q is not None:
                q_m[b], s_m[b] = q, sig
        # Pair bin: missing fraction x missing count; fall back to each singleton.
        cal_pair = defaultdict(list)
        for it in cal:
            cal_pair[(miss_bin_of(it["miss"]), bin_of(it["n_missing"]))].append(it)
        q_pair, s_pair = {}, {}
        for b, sub in cal_pair.items():
            if len(sub) < 100:
                continue
            sig, scores = signed_scores(sub, strict=True)
            q = conformal_quantile(scores, ALPHA)
            if q is not None:
                q_pair[b], s_pair[b] = q, sig
        global_eval = evaluate(test, {}, {}, {}, {}, {}, {}, g_q, g_sign)
        binned_eval = evaluate(test, q_pair, q_m, q_n, s_pair, s_m, s_n, g_q, g_sign)
        result["by_operation"][op] = {
            "global": global_eval, "binned": binned_eval,
            "bin_counts": {str(b): len(v) for b, v in cal_pair.items()},
            "q_global": round(g_q, 4) if g_q is not None else None,
            "q_bins": {str(b): round(q, 4) for b, q in q_pair.items()},
        }
        print(op, json.dumps(result["by_operation"][op], indent=2))
    (OUT / "e5b_rate_calibration.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()