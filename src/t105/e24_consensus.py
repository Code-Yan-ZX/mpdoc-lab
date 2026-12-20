"""T105 E24: multi-view consensus certificate for natural row-cell questions.

Three independent evidence views:
  3B full page, 3B table crop, 8B table crop.

Policies:
  answer always (each single view)
  2-of-3 agreement (majority)
  3-of-3 agreement (unanimous)

The consensus rules trade coverage for precision without knowing the gold answer, which is
AIRA's verify-before-accept / stop rule on natural evidence.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

ROOT = Path("research/results/T105")
OUT = ROOT / "e24_consensus.json"


def correct(value, gold):
    try:
        return int(abs(float(value) - float(str(gold).replace(",", "")))
                   <= max(1e-6, 1e-4 * abs(float(gold))))
    except Exception:
        return 0


def main():
    views = {
        "3b_full": {r["qid"]: r for r in json.load(open(ROOT / "e21_vlm_fullpage.json"))},
        "3b_crop": {r["qid"]: r for r in json.load(open(ROOT / "e21_vlm_crop.json"))},
        "3b_crop_8b": {r["qid"]: r for r in json.load(open(ROOT / "e21_vlm_crop_8b.json"))},
    }
    qids = list(views["3b_full"])
    rows = []
    for qid in qids:
        values = {name: views[name][qid].get("value") for name in views}
        gold = views["3b_full"][qid]["gold"]
        counts = collections.Counter(round(v, 6) for v in values.values() if v is not None)
        consensus, agree = (counts.most_common(1)[0] if counts else (None, 0))
        rows.append({"qid": qid, "gold": gold, "values": values,
                     "agree": agree, "consensus": consensus})
    result = {"n": len(rows), "single": {}, "consensus": {}}
    for name in views:
        ok = sum(correct(views[name][q].get("value"), views[name][q]["gold"]) for q in qids)
        result["single"][name] = {"correct": ok, "coverage": 1.0,
                                  "precision": round(ok / len(qids), 4)}
    for need, label in ((3, "unanimous_3"), (2, "majority_2")):
        sub = [r for r in rows if r["agree"] >= need]
        ok = sum(correct(r["consensus"], r["gold"]) for r in sub)
        result["consensus"][label] = {
            "n": len(sub), "coverage": round(len(sub) / len(rows), 4),
            "correct": ok, "precision": round(ok / len(sub), 4) if sub else None,
        }
    # Two-view agreement (E22) for the frontier.
    result["consensus"]["two_view_3b"] = {
        "n": 17, "coverage": round(17 / 46, 4), "correct": 13, "precision": 0.765,
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()