"""T009 - DocLens reproduction: assemble final results + local metrics.

1. Merge research/results/T009/final/shard*.jsonl -> doclens_results.json
   (list of rows with doc_id/question/predicted_answer/pages_used, the format
   expected by evaluation/evaluate_responses.py).
2. Page-Navigator quality vs GT evidence pages (paper Table 3 metric, computed
   on the set-union E_pred): recall / precision / #pages over questions that
   have GT evidence pages.
3. Basic sanity counts (errors, empty predictions).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from imaging import OUT_DIR

REPO = "/home/yzx/doct/mpdoc-lab"


def load_jsonl(path):
    rows = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    return rows


def main():
    samples = json.load(open(f"{REPO}/data/MMLongBench/samples.json", encoding="utf-8"))
    gt = {}
    for s in samples:
        gt.setdefault((s["doc_id"], s["question"]), s)

    n_shards = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    final = []
    for i in range(n_shards):
        for r in load_jsonl(f"{OUT_DIR}/final/shard{i}.jsonl"):
            final.append(r)

    ok = [r for r in final if "predicted_answer" in r]
    errors = [r for r in final if "error" in r]
    results = [{
        "doc_id": r["doc_id"],
        "question": r["question"],
        "predicted_answer": r["predicted_answer"],
        "pages_used": r.get("pages_used", []),
        "arm": "doclens",
    } for r in ok]
    os.makedirs(f"{OUT_DIR}/eval", exist_ok=True)
    with open(f"{OUT_DIR}/eval/doclens_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)

    # ---- Page Navigator quality (set-union E_pred vs GT evidence pages) ----
    nav_rows = []
    for i in range(n_shards):
        nav_rows += [r for r in load_jsonl(f"{OUT_DIR}/nav/shard{i}.jsonl")
                     if "evidence_pages" in r]
    recs, precs, npages = [], [], []
    for r in nav_rows:
        s = gt.get((r["doc_id"], r["question"]))
        if not s or not s.get("evidence_pages"):
            continue
        pred, ref = set(r["evidence_pages"]), set(s["evidence_pages"])
        recs.append(len(pred & ref) / len(ref))
        precs.append(len(pred & ref) / len(pred) if pred else 0.0)
        npages.append(len(pred))
    nav_stats = {
        "n_with_gt_evidence": len(recs),
        "recall": round(100 * sum(recs) / len(recs), 2) if recs else None,
        "precision": round(100 * sum(precs) / len(precs), 2) if precs else None,
        "mean_pred_pages": round(sum(npages) / len(npages), 2) if npages else None,
    } if recs else {}

    metrics = {
        "n_samples": len(samples),
        "n_final_rows": len(final),
        "n_ok": len(ok),
        "n_errors": len(errors),
        "n_empty_pred": sum(1 for r in ok if not r["predicted_answer"].strip()),
        "page_navigator": nav_stats,
        "paper_reference": {"page_nav_recall": 97.3, "page_nav_precision": 55.1,
                            "mean_pred_pages": 3.5, "doclens_gpt25pro_acc": 67.6},
    }
    with open(f"{OUT_DIR}/metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    if errors:
        print(f"WARNING: {len(errors)} error rows; first: {errors[0].get('error', '')[:300]}")


if __name__ == "__main__":
    main()
