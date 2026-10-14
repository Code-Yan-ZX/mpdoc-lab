# T011 analysis — per-arm accuracy + paired deltas (E vs ER vs EC), answerable/NA split,
# and accuracy-vs-#evidence-pages. Inputs: the three gpt-6-luna eval jsonl files.
# Usage: python analyze_t011.py --results_dir research/results/T011
import json, argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paired_stats import paired_stats

p = argparse.ArgumentParser()
p.add_argument("--results_dir", default=os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "research/results/T011"))
p.add_argument("--arms", nargs="+", default=["E", "ER", "EC"])
a = p.parse_args()

samples = json.load(open(os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data/MMLongBench/samples.json")))
gt = {f"{s['doc_id']}|{s['question']}": s for s in samples}

def load(arm):
    fp = os.path.join(a.results_dir, f"{arm}_eval_gpt6luna.jsonl")
    out = {}
    for line in open(fp):
        r = json.loads(line)
        # evaluate_responses.py rows: locate key fields robustly
        inp = r.get("input", {})
        key = f"{r.get('doc_id', inp.get('doc_id'))}|{r.get('question', inp.get('question'))}"
        out[key] = {"score": r.get("score"), "na": r.get("is_notanswerable_gt", False)}
    return out

arms = {arm: load(arm) for arm in a.arms}
keys = sorted(set.intersection(*[set(v) for v in arms.values()]))
print(f"paired keys: {len(keys)}\n")

def acc(scores, keys):
    if not keys:
        return 0.0
    return 100 * sum(1 for k in keys if scores[k]["score"]) / len(keys)

# per-arm headline
for arm in a.arms:
    sc = arms[arm]
    ans = [k for k in sc if not sc[k]["na"]]
    na = [k for k in sc if sc[k]["na"]]
    print(f"{arm}: overall {acc(sc, list(sc)):.2f} (n={len(sc)}) | "
          f"answerable {acc(sc, ans):.2f} (n={len(ans)}) | NA {acc(sc, na):.2f} (n={len(na)})")

# paired deltas vs E
base = a.arms[0]
print("\nPaired deltas vs E (positive = arm better than E):")
for arm in a.arms[1:]:
    for label, filt in [("all", lambda k: True),
                        ("answerable", lambda k: not arms[base][k]["na"]),
                        ("NA", lambda k: arms[base][k]["na"])]:
        ks = [k for k in keys if filt(k)]
        s1 = [1 if arms[base][k]["score"] else 0 for k in ks]
        s2 = [1 if arms[arm][k]["score"] else 0 for k in ks]
        st = paired_stats(s2, s1)  # a=arm, b=E
        print(f"  {arm} - E [{label:10s}]: {st['delta']:+.2f} "
              f"[{st['ci95'][0]:+.2f},{st['ci95'][1]:+.2f}] "
              f"McNemar p={st['mcnemar_p']:.4f} (w/l={st['wins']}/{st['losses']}, n={st['n']})")

# accuracy vs number of evidence pages (arm E vs ER vs EC)
print("\nBy GT evidence-page count:")
bymap = {}
for k, s in gt.items():
    if k not in arms[a.arms[0]]:
        continue
    n_ev = len(s["evidence_pages"]) if s["answer"] != "Not answerable" else 0
    b = "NA" if n_ev == 0 else ("1" if n_ev == 1 else ("2" if n_ev == 2 else "3+"))
    bymap.setdefault(b, []).append(k)
for b in ["NA", "1", "2", "3+"]:
    ks = bymap.get(b, [])
    row = " | ".join(f"{arm} {acc(arms[arm], ks):.1f}" for arm in a.arms)
    print(f"  ev_pages={b:3s} (n={len(ks)}): {row}")
