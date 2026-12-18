"""Freeze the Phase 1 stratified sample (dev/confirm by document)."""
import ast, hashlib, json, random
from pathlib import Path

V2 = "/home/yzx/doct/artifacts/datasets/MMLongBench-Doc-V2/data/samples.json"
QT = "/home/yzx/doct/artifacts/datasets/MMLongBench-Doc-V2/data/question_types.json"
PAGES = Path("research/results/T104/page_text.jsonl")
OUT = Path("research/results/T104/phase1_sample.jsonl")

TARGET = {"lookup": 80, "count": 70, "enumerate": 40, "compare": 25, "derive": 25}
SEED = 20261218


def main():
    pages = {}
    for line in PAGES.open():
        r = json.loads(line)
        pages.setdefault(r["doc_id"], {})[r["page"]] = r["text"]
    qt = {(x["doc_id"], x["question"]): x for x in json.load(open(QT))}
    cand = {}
    docs = sorted(pages)
    cutoff = int(len(docs) * 0.6)
    dev_docs = set(docs[:cutoff])
    for s in json.load(open(V2)):
        k = (s["doc_id"], s["question"])
        if k not in qt:
            continue
        gp = s["evidence_pages"]
        if isinstance(gp, str):
            try:
                gp = ast.literal_eval(gp)
            except Exception:
                gp = []
        n = max(pages[s["doc_id"]])
        gold = [p for p in gp if isinstance(p, int) and 1 <= p <= n]
        if not gold:
            continue
        # text-retrievable scope: every gold page has >=100 chars of native text
        if min(len(pages[s["doc_id"]][p]) for p in gold) < 100:
            continue
        rec = {"doc_id": s["doc_id"], "question": s["question"], "gold": gold,
               "task": qt[k]["task_type"], "fmt": s.get("answer_format"),
               "split": "dev" if s["doc_id"] in dev_docs else "confirm",
               "n_pages": n}
        cand.setdefault((rec["split"], rec["task"]), []).append(rec)
    rng = random.Random(SEED)
    sel = []
    for split in ["dev", "confirm"]:
        for task, want in TARGET.items():
            pool = cand.get((split, task), [])
            rng.shuffle(pool)
            frac = 0.6 if split == "dev" else 0.4
            take = max(1, round(want * frac))
            sel += pool[:take]
    sel.sort(key=lambda r: (r["split"], r["task"], r["doc_id"], r["question"]))
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sel) + "\n")
    from collections import Counter
    print("wrote", len(sel), Counter((r["split"], r["task"]) for r in sel))


if __name__ == "__main__":
    main()
