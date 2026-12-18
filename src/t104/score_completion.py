"""Score deletion-trained completion predictions against baselines."""
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, ".")
from src.t104.textret import bm25_rank, load as load_tokens

ROOT = Path("research/results/T104")


def pred_pages(parsed):
    if not isinstance(parsed, dict):
        return []
    v = parsed.get("missing_pages") or []
    out = []
    for x in v:
        try:
            out.append(int(x))
        except Exception:
            continue
    return out


def main(split="test"):
    rows = [json.loads(l) for l in open(ROOT / f"completion_eval_{split}.jsonl")]
    col = {(r["doc_id"], r["question"]): r["pages_ranking"]
           for r in map(json.loads, open("research/results/T008/retrieved/base_shard0.jsonl"))}
    tokens = load_tokens()
    agg = defaultdict(list)
    for r in rows:
        miss = set(r["missing"])
        if not miss:
            continue
        obs = set(r["observed"])
        doc = r["doc_id"]
        pred = [p for p in pred_pages(r["parsed"]) if p not in obs]
        # baselines
        rank = [p for p in col.get((doc, r["question"]), []) if p not in obs]
        nxt = rank[:3]
        bmq = bm25_rank(r["question"], tokens[doc])
        bm = [p for p in bmq if p not in obs][:3]
        rnd = random.Random(hash((doc, r["question"])) & 0xffff).sample(
            list(range(1, max(tokens[doc]) + 1)), 3)
        for name, cand in [("model", pred), ("next3", nxt), ("bm25q3", bm), ("random3", rnd)]:
            agg[(name, "task", r["task"])].append((
                bool(miss & set(cand[:1])), bool(miss & set(cand[:3])),
                len(miss & set(cand[:3])) / len(miss), len(set(cand[:3]))))
            agg[(name, "all", "all")].append((
                bool(miss & set(cand[:1])), bool(miss & set(cand[:3])),
                len(miss & set(cand[:3])) / len(miss), len(set(cand[:3]))))
    print("insufficient rows", len([r for r in rows if r["missing"]]))
    for key in sorted(agg):
        v = agg[key]
        print(f"{key[0]:8s} {key[2]:10s} n={len(v):3d} hit@1={statistics.mean(x[0] for x in v):.3f} "
              f"hit@3={statistics.mean(x[1] for x in v):.3f} rec3={statistics.mean(x[2] for x in v):.3f}")
    # sufficiency
    suff = [(bool((r["parsed"] or {}).get("sufficient")), not r["missing"]) for r in rows
            if isinstance(r["parsed"], dict)]
    if suff:
        acc = statistics.mean(s == g for s, g in suff)
        tp = sum(1 for s, g in suff if s and g); fp = sum(1 for s, g in suff if s and not g)
        fn = sum(1 for s, g in suff if not s and g); tn = sum(1 for s, g in suff if not s and not g)
        print(f"sufficiency acc={acc:.3f} tp={tp} fp={fp} fn={fn} tn={tn} n={len(suff)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "test")