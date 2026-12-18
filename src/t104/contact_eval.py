"""Evaluate contact-sheet page prediction against gold evidence pages."""
import glob
import json
import statistics
from pathlib import Path

ROOT = Path("research/results/T104")


def load_visual():
    out = {}
    for prefix, name in [("base", "colpali"), ("beamsearch_LoRA", "molorag")]:
        d = {}
        for f in glob.glob(f"research/results/T008/retrieved/{prefix}_shard*.jsonl"):
            for line in open(f):
                r = json.loads(line)
                d[(r["doc_id"], r["question"])] = r["pages_ranking"]
        out[name] = d
    return out


def main(name="contact_smoke"):
    rows = [json.loads(l) for l in open(ROOT / f"{name}.jsonl")]
    vis = load_visual()
    out = []
    for r in rows:
        key = (r["doc_id"], r["question"])
        gold = set(r["gold"])
        pred = r.get("pred_pages") or []
        rec = {"task": r["task"], "n_gold": len(gold), "n_pred": len(pred)}
        for k in [3, 5, 8, 10]:
            p = set(pred[:k])
            rec[f"cov@{k}"] = gold <= p if gold else None
            rec[f"rec@{k}"] = len(gold & p) / len(gold) if gold else None
            rec[f"prec@{k}"] = len(gold & p) / len(p) if p else 0.0
            cr = vis["colpali"].get(key)
            if cr:
                rec[f"col_cov@{k}"] = gold <= set(cr[:k])
                rec[f"col_rec@{k}"] = len(gold & set(cr[:k])) / len(gold)
            mr = vis["molorag"].get(key)
            if mr:
                rec[f"mol_cov@{k}"] = gold <= set(mr[:k])
                rec[f"mol_rec@{k}"] = len(gold & set(mr[:k])) / len(gold)
        out.append(rec)
    print(f"{name}: n={len(out)}")
    for task in sorted({r["task"] for r in out}):
        sub = [r for r in out if r["task"] == task]
        print(f"\n{task} n={len(sub)}")
        for k in [3, 5, 8]:
            def m(x):
                v = [r[x] for r in sub if r.get(x) is not None]
                return statistics.mean(v) if v else float("nan")
            print(f"  k={k}: contact cov={m(f'cov@{k}'):.3f} rec={m(f'rec@{k}'):.3f} "
                  f"prec={m(f'prec@{k}'):.3f} | colpali rec={m(f'col_rec@{k}'):.3f} "
                  f"cov={m(f'col_cov@{k}'):.3f} | molorag rec={m(f'mol_rec@{k}'):.3f}")
    (ROOT / f"{name}_eval.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "contact_smoke")