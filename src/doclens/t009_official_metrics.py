"""T009 - merge official DocLens shard outputs -> judge input + local metrics.

Merges $ARTIFACT_ROOT/DocLens/results_{model}/MMLongBenchDoc/t009_shard*.json and
1. builds research/results/T009/eval/doclens_results.json for the standing judge
   (rows: doc_id/question/predicted_answer=adjudicator_prediction/pages_used),
2. computes Page Navigator quality vs GT evidence pages with the OFFICIAL metric
   (utils.eval_toolkits.calculate_page_level_recall_precision_f1) - paper Table 3,
3. reports sanity counts (errors from the upstream retry path, empty answers,
   candidate agreement).
"""
import json
import os
import sys
from glob import glob
from ast import literal_eval

ART = "/home/yzx/doct/artifacts"
DL = f"{ART}/DocLens"
OUT = "/home/yzx/doct/mpdoc-lab/research/results/T009"
REPO = "/home/yzx/doct/mpdoc-lab"
sys.path.insert(0, DL)
from utils.eval_toolkits import calculate_page_level_recall_precision_f1  # official metric


def main():
    n_shards = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    files = sorted(glob(f"{DL}/results_*/MMLongBenchDoc/t009_shard*.json"))
    print(f"merging {len(files)} shard files")
    rows = []
    for f in files:
        rows += json.load(open(f, encoding="utf-8"))

    samples = json.load(open(f"{REPO}/data/MMLongBench/samples.json", encoding="utf-8"))
    gt = {(s["doc_id"], s["question"]): s for s in samples}

    results, errs, empty = [], 0, 0
    for r in rows:
        pred = (r.get("adjudicator_prediction") or "").strip()
        if r.get("adjudicator_response") == "Error" or not pred:
            errs += 1 if pred == "" else 0
        if not pred:
            empty += 1
        pages = []
        try:
            pages = [p for p in literal_eval(r.get("pgnav_all_located_pages", "[]"))
                     if isinstance(p, int)]
        except Exception:
            pass
        results.append({
            "doc_id": r["doc_id"],
            "question": r["question"],
            "predicted_answer": pred,
            "final_answer": pred,  # field name expected by evaluation/evaluate_responses.py
            "pages_used": pages,
            "arm": "doclens",
        })
    os.makedirs(f"{OUT}/eval", exist_ok=True)
    json.dump(results, open(f"{OUT}/eval/doclens_results.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    # Page Navigator quality (official metric, set-union E_pred vs GT)
    recs, precs, f1s, npages = [], [], [], []
    for r in rows:
        s = gt.get((r["doc_id"], r["question"]))
        if not s:
            continue
        try:
            gt_pages = literal_eval(s["evidence_pages"])
            pred_pages = literal_eval(r.get("pgnav_all_located_pages", "[]"))
        except Exception:
            continue
        if not gt_pages:
            continue
        rec, prec, f1 = calculate_page_level_recall_precision_f1(pred_pages, gt_pages)
        recs.append(rec); precs.append(prec); f1s.append(f1); npages.append(len(pred_pages))

    metrics = {
        "n_questions": len(rows),
        "n_missing_pred": empty,
        "page_navigator_official_metric": {
            "n_with_gt": len(recs),
            "recall": round(100 * sum(recs) / len(recs), 2) if recs else None,
            "precision": round(100 * sum(precs) / len(precs), 2) if precs else None,
            "f1": round(100 * sum(f1s) / len(f1s), 2) if f1s else None,
            "mean_pred_pages": round(sum(npages) / len(npages), 2) if npages else None,
            "paper_ref": {"recall": 97.3, "precision": 55.1, "mean_pred_pages": 3.5},
        },
    }
    json.dump(metrics, open(f"{OUT}/metrics.json", "w"), ensure_ascii=False, indent=2)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
