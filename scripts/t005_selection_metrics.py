"""T005: page-selection metrics for baseline (R2) vs contrastive arm (no API needed).

Per arm:
  gt_coverage      = |selected ∩ GT evidence| / |GT evidence|   (T004 convention, capped sel at 9)
  hit_rate_any     = fraction of samples with >=1 GT page selected
  full_coverage    = all GT pages selected
  precision        = |selected ∩ GT| / |selected|
  ceiling          = GT pages available in the top-30 candidate cache (selection-agnostic)
Per-sample rows saved for later confusion case analysis (year/entity/table).
"""
import argparse
import hashlib
import json
from collections import defaultdict

p = argparse.ArgumentParser()
p.add_argument("--baseline_results", default="research/results/T002/full_R2_results.json")
p.add_argument("--contrastive_results", default="research/results/T005/contrastive_results.json")
p.add_argument("--samples_file", default="data/MMLongBench/samples.json")
p.add_argument("--top_pages_cache", default="data/MMLongBench/query_top_pages/top_pages_k30_full.json")
p.add_argument("--out_json", default="research/results/T005/selection_metrics.json")
p.add_argument("--out_rows", default="research/results/T005/selection_rows.jsonl")
p.add_argument("--max_pages", type=int, default=9)
args = p.parse_args()


def qkey(doc_id, question):
    return hashlib.sha1(f"{doc_id}\n{question}".encode("utf-8")).hexdigest()


gt = {(s["doc_id"], s["question"]): s for s in json.load(open(args.samples_file))}
cache = json.load(open(args.top_pages_cache))["entries"]


def load_sel(path):
    out = {}
    for r in json.load(open(path)):
        key = (r["input"]["doc_id"], r["input"]["question"])
        pages = []
        for pg in r.get("relevant_pages", []):
            try:
                pi = int(pg)
            except Exception:
                continue
            if pi > 0 and pi not in pages:
                pages.append(pi)
        out[key] = pages[: args.max_pages]
    return out


arms = {"baseline_R2": load_sel(args.baseline_results),
        "contrastive": load_sel(args.contrastive_results)}

metrics = {}
rows = []
for arm, sel in arms.items():
    cov, hits, fulls, precs, ceils = [], 0, 0, [], []
    for key, pages in sel.items():
        s = gt.get(key)
        if not s:
            continue
        gtp = {int(x) for x in (s.get("evidence_pages") or [])}
        if not gtp:
            continue
        cands = {int(x) for x in (cache.get(qkey(*key), {}).get("top_pages") or [])}
        selset = set(pages)
        inter = selset & gtp
        cov.append(len(inter) / len(gtp))
        hits += bool(inter)
        fulls += (inter == gtp)
        precs.append(len(inter) / len(selset) if selset else 0.0)
        ceils.append(len(gtp & cands) / len(gtp))
        rows.append({"arm": arm, "doc_id": key[0], "question": key[1],
                     "gt_pages": sorted(gtp), "selected": pages,
                     "coverage": len(inter) / len(gtp),
                     "missed_gt": sorted(gtp - selset),
                     "false_sel": sorted(selset - gtp),
                     "gt_in_top30": sorted(gtp & cands)})
    n = len(cov)
    metrics[arm] = {
        "n": n,
        "gt_coverage_mean": sum(cov) / n,
        "hit_rate_any": hits / n,
        "full_coverage": fulls / n,
        "precision_mean": sum(precs) / n,
        "top30_ceiling_mean": sum(ceils) / n,
    }

# paired delta on shared keys
shared = set(arms["baseline_R2"]) & set(arms["contrastive"])
b, c = [], []
for key in shared:
    s = gt.get(key)
    if not s or not (s.get("evidence_pages") or []):
        continue
    gtp = {int(x) for x in s["evidence_pages"]}
    sb = set(arms["baseline_R2"][key][: args.max_pages])
    sc = set(arms["contrastive"][key][: args.max_pages])
    b.append(len(sb & gtp) / len(gtp))
    c.append(len(sc & gtp) / len(gtp))
d = [ci - bi for bi, ci in zip(b, c)]
metrics["paired"] = {"n": len(d), "mean_delta_coverage": sum(d) / len(d),
                     "n_improved": sum(1 for x in d if x > 0),
                     "n_regressed": sum(1 for x in d if x < 0),
                     "n_same": sum(1 for x in d if x == 0)}

with open(args.out_json, "w") as f:
    json.dump(metrics, f, indent=2)
with open(args.out_rows, "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(json.dumps(metrics, indent=2))
