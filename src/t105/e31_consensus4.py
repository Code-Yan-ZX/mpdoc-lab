"""T105 E31: resolution-guided multi-view consensus (four views).

Views: 3B full, 3B table crop, 8B table crop at 700 px, 8B table crop at 900 px.
A higher-resolution view is acquired as the fourth evidence source; consensus rules trade
coverage for precision.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

ROOT = Path("research/results/T105")
OUT = ROOT / "e31_consensus4.json"
FILES = {
    "3b_full": "e21_vlm_fullpage.json",
    "3b_crop": "e21_vlm_crop.json",
    "8b_700": "e21_vlm_crop_8b.json",
    "8b_900": "e21_vlm_crop_8b900.json",
}


def correct(value, gold):
    try:
        return int(abs(float(value) - float(str(gold).replace(",", "")))
                   <= max(1e-6, 1e-4 * abs(float(gold))))
    except Exception:
        return 0


def main():
    views = {name: {r["qid"]: r for r in json.load(open(ROOT / path))}
             for name, path in FILES.items()}
    qids = list(views["3b_full"])
    rows = []
    for qid in qids:
        values = {name: views[name][qid].get("value") for name in views}
        gold = views["3b_full"][qid]["gold"]
        counts = collections.Counter(round(v, 6) for v in values.values() if v is not None)
        consensus, agree = counts.most_common(1)[0] if counts else (None, 0)
        rows.append({"qid": qid, "gold": gold, "agree": agree, "consensus": consensus,
                     "values": values})
    result = {"n": len(rows), "single": {}, "consensus": {}}
    for name in views:
        ok = sum(correct(views[name][q].get("value"), views[name][q]["gold"]) for q in qids)
        result["single"][name] = {"correct": ok, "coverage": 1.0,
                                  "precision": round(ok / len(qids), 4)}
    for need, label in ((4, "unanimous_4"), (3, "majority_3of4"), (2, "plurality_2of4")):
        sub = [r for r in rows if r["agree"] >= need]
        ok = sum(correct(r["consensus"], r["gold"]) for r in sub)
        result["consensus"][label] = {
            "n": len(sub), "coverage": round(len(sub) / len(rows), 4),
            "correct": ok, "precision": round(ok / len(sub), 4) if sub else None,
        }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()