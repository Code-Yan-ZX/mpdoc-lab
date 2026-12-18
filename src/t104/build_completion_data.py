"""Build deletion-completion training data: (question, observed pages, directory) -> missing pages.

Document-level split. Observed sets are sampled around the frozen ColPali ranking so that
training matches inference (top-3 observed), with augmentation for robustness.
"""
import json
import random
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path("research/results/T104")
V2 = "/home/yzx/doct/artifacts/datasets/MMLongBench-Doc-V2/data/samples.json"
QT = "/home/yzx/doct/artifacts/datasets/MMLongBench-Doc-V2/data/question_types.json"
SEED = 20261219


def clean(t, n=120):
    return re.sub(r"\s+", " ", t).strip()[:n]


def kind_of(text):
    low = text.lower()
    if "table" in low:
        return "table"
    if "figure" in low or "fig." in low:
        return "figure"
    if "chart" in low:
        return "chart"
    if len(text.strip()) < 80:
        return "visual"
    return "text"


def main():
    text = defaultdict(dict)
    for line in open(ROOT / "page_text.jsonl"):
        r = json.loads(line)
        text[r["doc_id"]][r["page"]] = r["text"]
    col = {(r["doc_id"], r["question"]): r["pages_ranking"]
           for r in map(json.loads, open("research/results/T008/retrieved/base_shard0.jsonl"))}
    qt = {(x["doc_id"], x["question"]): x for x in json.load(open(QT))}
    samples = json.load(open(V2))

    docs = sorted(text)
    rng = random.Random(SEED)
    rng.shuffle(docs)
    n = len(docs)
    split_of = {}
    for i, d in enumerate(docs):
        split_of[d] = "train" if i < int(n * 0.62) else ("dev" if i < int(n * 0.78) else "test")

    rows = []
    for s in samples:
        d, q = s["doc_id"], s["question"]
        if d not in text or (d, q) not in qt:
            continue
        n_pages = max(text[d])
        gp = s["evidence_pages"]
        if isinstance(gp, str):
            import ast
            try:
                gp = ast.literal_eval(gp)
            except Exception:
                gp = []
        gold = sorted({p for p in gp if isinstance(p, int) and 1 <= p <= n_pages})
        if not gold:
            continue
        rank = [p for p in col.get((d, q), []) if p <= n_pages]
        if not rank:
            rank = list(range(1, n_pages + 1))
        directory = "\n".join(f"p{p}: {clean(text[d][p])}" for p in sorted(text[d]))
        base = {"doc_id": d, "question": q, "task": qt[(d, q)]["task_type"],
                "fmt": s.get("answer_format"), "n_pages": n_pages, "gold": gold}
        variants = []
        # v0: exactly the inference observation (top-3)
        variants.append(("top3", rank[:3]))
        # v1: top-2 + one gold page (if any)
        if gold:
            g = [p for p in gold if p not in rank[:2]]
            if g:
                variants.append(("top2+gold", rank[:2] + [rng.choice(g)]))
        # v2: random 2 from top-6
        variants.append(("rand2", rng.sample(rank[:min(6, len(rank))], min(2, len(rank)))))
        # v3: top-4
        variants.append(("top4", rank[:4]))
        for name, S in variants:
            S = sorted(set(S))
            missing = [p for p in gold if p not in S]
            target = {
                "sufficient": len(missing) == 0,
                "missing_pages": missing[:5],
                "missing_type": "none" if not missing else kind_of(text[d][missing[0]]),
            }
            observed = "\n\n".join(f"[page {p}]\n{clean(text[d][p], 900)}" for p in S)
            prompt = (f"You are reading a {n_pages}-page document. You have read pages {S}.\n"
                      f"Question: {q}\nTask type: {base['task']}\n\n"
                      f"Page directory:\n{directory}\n\nObserved pages:\n{observed}\n\n"
                      "Decide whether the observed evidence is sufficient. If not, name the "
                      "page numbers that contain the missing evidence and its type.\n"
                      'Return only JSON: {"sufficient": bool, "missing_pages": [ints], '
                      '"missing_type": "table|figure|chart|text|visual|none"}')
            rows.append({**base, "variant": name, "observed": S, "missing": missing,
                         "target": target, "split": split_of[d], "prompt": prompt})
    for sp in ["train", "dev", "test"]:
        sub = [r for r in rows if r["split"] == sp]
        p = ROOT / f"completion_{sp}.jsonl"
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sub) + "\n")
        insuff = sum(1 for r in sub if r["missing"])
        print(sp, len(sub), "docs", len({r['doc_id'] for r in sub}),
              "insufficient", insuff, "sufficient", len(sub) - insuff)
    r = next(x for x in rows if x["split"] == "train" and x["missing"])
    print("\nEXAMPLE TARGET", r["target"], "gold", r["gold"], "obs", r["observed"])
    print(r["prompt"][:900])


if __name__ == "__main__":
    main()