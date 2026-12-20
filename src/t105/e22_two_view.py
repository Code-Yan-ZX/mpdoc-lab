"""T105 E22: two-view verification certificate on natural row-cell questions.

The E21 pipeline reads the two named values twice: from the full evidence pages and from
the gold table crop. If the two computed answers agree, accept; otherwise abstain (or
acquire another view). This is AIRA's verify-before-accept rule with no gold answer.

Outputs the agreement coverage/precision and a risk-coverage curve sorted by the relative
distance between the two views.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path("research/results/T105")
OUT = ROOT / "e22_two_view.json"


def correct(value, gold):
    try:
        return int(abs(float(value) - float(str(gold).replace(",", "")))
                   <= max(1e-6, 1e-4 * abs(float(gold))))
    except Exception:
        return 0


def cluster_ci(rows, key, draws=5000, seed=0):
    by_doc = defaultdict(list)
    for row in rows:
        by_doc[row["doc"]].append(row[key])
    docs = sorted(by_doc)
    rng = random.Random(seed)
    rates = []
    for _ in range(draws):
        sample = [rng.choice(docs) for _ in docs]
        vals = [v for d in sample for v in by_doc[d]]
        rates.append(sum(vals) / len(vals))
    rates.sort()
    return [round(rates[int(0.025 * (len(rates) - 1))], 3),
            round(rates[int(0.975 * (len(rates) - 1))], 3)]


def main():
    full = {r["qid"]: r for r in json.load(open(ROOT / "e21_vlm_fullpage.json"))}
    crop = {r["qid"]: r for r in json.load(open(ROOT / "e21_vlm_crop.json"))}
    rows = []
    for qid, f in full.items():
        c = crop.get(qid)
        if not c:
            continue
        vf, vc, gold = f.get("value"), c.get("value"), f["gold"]
        if vf is None or vc is None:
            dist = 1e9
        else:
            dist = abs(vf - vc) / max(1.0, abs(vf), abs(vc))
        rows.append({"qid": qid, "doc": qid.split("__")[0], "dist": dist,
                     "full": correct(vf, gold), "crop": correct(vc, gold),
                     "agree": dist == 0})
    rows.sort(key=lambda r: r["dist"])
    agree = [r for r in rows if r["agree"]]
    curve = []
    for frac in (0.1, 0.2, 0.3, 0.37, 0.5, 0.65, 0.75, 0.9, 1.0):
        k = max(1, int(frac * len(rows)))
        sub = rows[:k]
        curve.append({"coverage": round(k / len(rows), 3), "k": k,
                      "full": round(sum(r["full"] for r in sub) / k, 3),
                      "crop": round(sum(r["crop"] for r in sub) / k, 3),
                      "max_distance": round(sub[-1]["dist"], 4)})
    result = {
        "n": len(rows),
        "agreement": {
            "n": len(agree),
            "coverage": round(len(agree) / len(rows), 4),
            "full_correct": sum(r["full"] for r in agree),
            "full_precision": round(sum(r["full"] for r in agree) / len(agree), 4),
            "full_ci95": cluster_ci(agree, "full"),
            "crop_correct": sum(r["crop"] for r in agree),
            "crop_precision": round(sum(r["crop"] for r in agree) / len(agree), 4),
            "crop_ci95": cluster_ci(agree, "crop"),
        },
        "always_full": {"accuracy": round(sum(r["full"] for r in rows) / len(rows), 4)},
        "always_crop": {"accuracy": round(sum(r["crop"] for r in rows) / len(rows), 4)},
        "curve": curve,
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()