# Merge T011 per-sample jsonl -> judge-format results.json (T002 schema) for one arm.
# Usage: python merge_t011.py --arm E [--results_dir research/results/T011]
import json, argparse, os

p = argparse.ArgumentParser()
p.add_argument("--arm", required=True)
p.add_argument("--results_dir", default=os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "research/results/T011"))
a = p.parse_args()

samples = json.load(open(os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data/MMLongBench/samples.json")))
rows = [json.loads(l) for l in open(os.path.join(a.results_dir, f"{a.arm}_samples.jsonl"))]
bypred = {}
for r in rows:
    if "error" in r:
        continue
    bypred[f"{r['doc_id']}|{r['question']}"] = r

out, missing = [], 0
for s in samples:
    r = bypred.get(f"{s['doc_id']}|{s['question']}")
    if r is None:
        missing += 1
        continue
    out.append({"input": s, "final_answer": r.get("predicted_answer") or ""})

dst = os.path.join(a.results_dir, f"{a.arm}_results.json")
json.dump(out, open(dst, "w"), ensure_ascii=False, indent=1)
print(f"{a.arm}: wrote {len(out)} rows to {dst}; missing={missing} (of {len(samples)})")
