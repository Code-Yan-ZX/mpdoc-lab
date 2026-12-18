"""T104 Phase 1 evaluation: page coverage of query-planning arms (no model calls)."""
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, ".")
from src.t104.textret import bm25_rank, load as load_tokens

ROOT = Path("research/results/T104")
PLANS = ROOT / "plans.jsonl"
SAMPLE = ROOT / "phase1_sample.jsonl"
T008 = Path("research/results/T008/retrieved/base_shard0.jsonl")


def rrf(rankings, k=60):
    scores = defaultdict(float)
    for rank in rankings:
        for i, p in enumerate(rank):
            scores[p] += 1.0 / (k + i + 1)
    return [p for p, _ in sorted(scores.items(), key=lambda x: -x[1])]


def metrics(rank, gold, ks=(1, 3, 5, 10)):
    g = set(gold)
    out = {}
    for k in ks:
        top = set(rank[:k])
        out[f"cov@{k}"] = g <= top
        out[f"rec@{k}"] = len(g & top) / len(g)
    return out


def main():
    frozen = [json.loads(l) for l in SAMPLE.open()]
    plans = {}
    for line in PLANS.open():
        r = json.loads(line)
        if r.get("split"):
            plans[(r["doc_id"], r["question"], r["arm"])] = r
    docs = load_tokens()
    col = {(r["doc_id"], r["question"]): r["pages_ranking"]
           for r in map(json.loads, T008.open())}
    rows = []
    for s in frozen:
        key = (s["doc_id"], s["question"])
        pages = docs[s["doc_id"]]
        q = s["question"]
        ranks = {}
        ranks["Q"] = bm25_rank(q, pages)
        for arm in ["generic", "typed"]:
            rec = plans.get((key[0], key[1], arm))
            if not rec or not rec.get("parsed"):
                continue
            queries = [q] + [str(x) for x in (rec["parsed"].get("queries") or [])
                             if isinstance(x, str) and x.strip()]
            ranks[arm] = rrf([bm25_rank(x, pages) for x in queries])
        cr = col.get(key)
        if cr is not None:
            n = max(pages)
            tail = [p for p in range(1, n + 1) if p not in cr]
            ranks["colpali"] = list(cr) + tail
            ranks["hybrid"] = rrf([ranks["Q"], ranks["colpali"]])
        row = {"doc_id": s["doc_id"], "question": q, "task": s["task"],
               "split": s["split"], "gold": s["gold"], "fmt": s["fmt"],
               "n_queries": {a: (len(plans[key + (a,)]["parsed"].get("queries") or [])
                                 if plans.get(key + (a,)) and plans[key + (a,)].get("parsed") else 0)
                             for a in ["generic", "typed"]}}
        for arm, rank in ranks.items():
            row[arm] = metrics(rank, s["gold"])
        rows.append(row)
    agg = {}
    for arm in ["Q", "generic", "typed", "colpali", "hybrid"]:
        agg[arm] = {f"{m}@{k}": statistics.mean(r[arm][f"{m}@{k}"] for r in rows
                                                if arm in r)
                    for m in ["cov", "rec"] for k in [1, 3, 5, 10]}
        agg[arm]["n"] = sum(1 for r in rows if arm in r)
    by_task = {}
    for task in sorted({r["task"] for r in rows}):
        sub = [r for r in rows if r["task"] == task]
        by_task[task] = {"n": len(sub)}
        for arm in ["Q", "generic", "typed", "hybrid"]:
            if any(arm in r for r in sub):
                by_task[task][arm] = {
                    "cov@3": statistics.mean(r[arm]["cov@3"] for r in sub if arm in r),
                    "cov@5": statistics.mean(r[arm]["cov@5"] for r in sub if arm in r),
                }
    out = {"n": len(rows), "overall": agg, "by_task": by_task,
           "n_plans": len(plans)}
    (ROOT / "phase1_eval.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["overall"], indent=2))
    print("\nby task (cov@5):")
    for t, v in by_task.items():
        print(t, v["n"], {a: round(v[a]["cov@5"], 3) for a in ["Q", "generic", "typed"] if a in v})


if __name__ == "__main__":
    main()