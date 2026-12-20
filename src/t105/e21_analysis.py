"""T105 E21 analysis: QA-image pipeline vs the T104 parsed/gold-cell baselines.

The PubTables-QA annotations and the released page images are internally consistent, but
the PMC OA PDFs used by T104 have a different pagination/version. E21 runs a schema-guided
VLM on the QA images (`images/{doc}/page_i.jpg`) and computes the answer programmatically.

Variants:
  fullpage  the released evidence images
  crop      the same images cropped to the annotation table bbox (gold table region)

Baselines: T104 POTATR on the PMC PDFs (7/46) and T104 gold cells (15/46).
"""
from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path

ROOT104 = Path("research/results/T104")
ROOT105 = Path("research/results/T105")
OUT = ROOT105 / "e21_analysis.json"


def correct(value, gold):
    try:
        return int(abs(float(value) - float(str(gold).replace(",", "")))
                   <= max(1e-6, 1e-4 * abs(float(gold))))
    except Exception:
        return 0


def load(path):
    return {r["qid"]: r for r in json.load(open(path))}


def cluster_ci(docs, values, draws=5000, seed=0):
    by_doc = defaultdict(list)
    for doc, value in zip(docs, values):
        by_doc[doc].append(value)
    keys = sorted(by_doc)
    rng = random.Random(seed)
    rates = []
    for _ in range(draws):
        sample = [rng.choice(keys) for _ in keys]
        vals = [v for k in sample for v in by_doc[k]]
        rates.append(sum(vals) / len(vals))
    rates.sort()
    return [round(rates[int(0.025 * (len(rates) - 1))], 4),
            round(rates[int(0.975 * (len(rates) - 1))], 4)]


def mcnemar(a, b, qids):
    bb = sum(1 for q in qids if a[q] and not b[q])
    cc = sum(1 for q in qids if b[q] and not a[q])
    if bb + cc:
        k = min(bb, cc)
        p = min(1.0, 2 * sum(math.comb(bb + cc, i) for i in range(k + 1)) / (2 ** (bb + cc)))
    else:
        p = 1.0
    return {"b": bb, "c": cc, "p": round(p, 5)}


def main():
    full = load(ROOT105 / "e21_vlm_fullpage.json")
    crop = load(ROOT105 / "e21_vlm_crop.json")
    potatr = load(ROOT104 / "pubtables_cell_full.json")
    gold = load(ROOT104 / "pubtables_gold_cell.json")

    def successes(source):
        return {q: correct(r.get("value"), r.get("gold") or r.get("answer"))
                for q, r in source.items()}

    systems = {"fullpage": successes(full), "crop": successes(crop),
               "potatr": successes(potatr), "gold_cells": successes(gold)}
    qids = [q for q in full if q in potatr]
    result = {"n": len(qids), "systems": {}}
    for name, scores in systems.items():
        vals = [scores[q] for q in qids]
        docs = [full[q]["qid"].split("__")[0] for q in qids]
        result["systems"][name] = {
            "correct": sum(vals),
            "accuracy": round(sum(vals) / len(vals), 4),
            "ci95": cluster_ci(docs, vals),
        }
    result["paired_vs_potatr"] = {
        name: mcnemar(systems[name], systems["potatr"], qids)
        for name in ("fullpage", "crop", "gold_cells")
    }
    result["paired_crop_vs_fullpage"] = mcnemar(systems["crop"], systems["fullpage"], qids)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()