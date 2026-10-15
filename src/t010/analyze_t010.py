# T010 analysis — retry x page-cap ablation attribution (gpt-6-luna).
# A0 = existing T002-R2 eval (full_R2_eval_gpt6luna.jsonl); A1/A2/A3 from chain.
# Usage: python analyze_t010.py
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "src/t011"))
from paired_stats import paired_stats

R = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "research/results")


def load(fp):
    def norm(v):
        if isinstance(v, list):
            v = " ".join(str(x) for x in v)
        return (v or "").strip() if isinstance(v, str) else (str(v) if v else "")

    out = {}
    for line in open(fp):
        r = json.loads(line)
        if r.get("error"):  # value-based (rows always carry error=None key)
            out[(r["doc_id"], r["question"])] = {"score": 0, "empty": True, "na": False}
            continue
        out[(r["doc_id"], r["question"])] = {
            "score": int(r.get("score", 0) or 0),
            "empty": not norm(r.get("predicted_answer")),
            "na": bool(r.get("is_notanswerable_gt", False)),
        }
    return out


FILES = {
    "A0 (retry3,cap9)": f"{R}/T002/full_R2_eval_gpt6luna.jsonl",
    "A1 (retry1,cap9)": f"{R}/T010/A1_eval_gpt6luna.jsonl",
    "A2 (retry3,cap0)": f"{R}/T010/A2_eval_gpt6luna.jsonl",
    "A3 (retry1,cap0)": f"{R}/T010/A3_eval_gpt6luna.jsonl",
}
arms = {k: load(v) for k, v in FILES.items()}
keys = sorted(set.intersection(*[set(v) for v in arms.values()]))
print(f"paired keys: {len(keys)}\n")

for name, sc in arms.items():
    n_empty = sum(1 for v in sc.values() if v["empty"])
    ans = [k for k in keys if not sc[k]["na"]]
    na = [k for k in keys if sc[k]["na"]]
    acc = lambda ks: 100 * sum(1 for k in ks if sc[k]["score"]) / max(1, len(ks))
    print(f"{name}: overall {acc(keys):.2f} | answerable {acc(ans):.2f} | NA {acc(na):.2f} "
          f"| empty-pred {n_empty}")

names = list(FILES)
print("\nMarginal + interaction effects (paired, positive favors first):")
pairs = [(names[0], names[1], "retry effect @cap9"),
         (names[0], names[2], "cap effect @retry3"),
         (names[3], names[1], "cap effect @retry1"),
         (names[3], names[2], "retry effect @cap0"),
         (names[0], names[3], "full interaction A0-A3")]
for fa, fb, label in pairs:
    a_ = [1 if arms[fa][k]["score"] else 0 for k in keys]
    b_ = [1 if arms[fb][k]["score"] else 0 for k in keys]
    st = paired_stats(a_, b_)
    print(f"  {label:24s} {fa} - {fb}: {st['delta']:+.2f} "
          f"[{st['ci95'][0]:+.2f},{st['ci95'][1]:+.2f}] p={st['mcnemar_p']:.4f} "
          f"(w/l={st['wins']}/{st['losses']})")
