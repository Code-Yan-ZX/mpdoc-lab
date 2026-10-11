"""T008 - MoLoRAG reproduction: final metrics.

QA accuracy  : mean(binary_correctness) from *_eval_gpt6luna.jsonl (gpt-6-luna judge,
               evaluation/evaluate_responses.py, --add_notanswerable; same protocol as T002-T007).
RAG quality  : recall@k / precision@k / ndcg@k / mrr@k vs GT evidence_pages, verbatim metric
               definitions from MoLoRAG evaluate/eval_rag.py, k in {1,3,5,10}.
"""
import json
import os
from math import log2

REPO = "/home/yzx/doct/mpdoc-lab"
T8 = f"{REPO}/research/results/T008"
K_LIST = [1, 3, 5, 10]


def ndcg_cell(ground_truth, prediction, k):
    k = min(len(prediction), len(ground_truth), k)
    dcg = sum(1.0 / log2(i + 2) for i, doc_id in enumerate(prediction[:k]) if doc_id in ground_truth)
    idcg = sum(1.0 / log2(i + 2) for i in range(k))
    return dcg / idcg * 100.0 if idcg else 0.0


def mrr_cell(ground_truth, prediction, k):
    for i, item in enumerate(prediction[:k]):
        if item in ground_truth:
            return (1.0 / (i + 1)) * 100.0
    return 0.0


def rag_metrics(pred_pages, gt_pages):
    m = {}
    for k in K_LIST:
        cur_pred = pred_pages[:k]
        inter = len(set(cur_pred) & set(gt_pages))
        m[f"recall@{k}"] = inter / len(gt_pages) * 100.0
        m[f"precision@{k}"] = inter / len(cur_pred) * 100.0 if cur_pred else 0.0
        m[f"irrelevant@{k}"] = (len(cur_pred) - inter) / len(cur_pred) * 100.0 if cur_pred else 0.0
        m[f"ndcg@{k}"] = ndcg_cell(gt_pages, cur_pred, k)
        m[f"mrr@{k}"] = mrr_cell(gt_pages, cur_pred, k)
    return m


def main():
    import ast
    samples = json.load(open(f"{REPO}/data/MMLongBench/samples.json"))
    gt_by_key = {(s["doc_id"], s["question"]): s for s in samples}
    out = {"rag": {}, "qa": {}}

    # ---- RAG metrics per arm ----
    for arm in ["base", "beamsearch", "beamsearch_LoRA"]:
        per = {f"{m}@{k}": [] for m in ["recall", "precision", "ndcg", "mrr", "irrelevant"] for k in K_LIST}
        n_used = 0
        for shard_file in sorted(os.listdir(f"{T8}/retrieved")):
            # exact arm match: "beamsearch" must NOT swallow "beamsearch_LoRA_*"
            if not (shard_file.startswith(f"{arm}_shard") and shard_file.endswith(".jsonl")):
                continue
            for line in open(f"{T8}/retrieved/{shard_file}"):
                r = json.loads(line)
                s = gt_by_key.get((r["doc_id"], r["question"]))
                if s is None:
                    continue
                ev = s.get("evidence_pages", [])
                if isinstance(ev, str):
                    try:
                        ev = ast.literal_eval(ev)
                    except Exception:
                        ev = []
                if not ev:
                    continue  # official: skip samples without GT evidence pages
                n_used += 1
                for k, v in rag_metrics(r["pages_ranking"], list(ev)).items():
                    per[k].append(v)
        out["rag"][arm] = {k: round(sum(v) / len(v), 2) for k, v in per.items() if v} | {"n": n_used}
        print(f"[rag] {arm}: n={n_used} recall@3={out['rag'][arm].get('recall@3')}")

    # ---- QA accuracy per arm ----
    for arm in ["base", "beamsearch", "beamsearch_LoRA"]:
        path = f"{T8}/eval/{arm}_eval_gpt6luna.jsonl"
        if not os.path.exists(path):
            continue
        rows = [json.loads(l) for l in open(path)]
        scored = [r for r in rows if r.get("score") in (0, 1)]
        n = len(scored)
        correct = sum(r["score"] for r in scored)
        na = [r for r in scored if r.get("is_notanswerable_gt")]
        ans = [r for r in scored if not r.get("is_notanswerable_gt")]
        out["qa"][arm] = {
            "n_total_rows": len(rows),
            "n_scored": n,
            "n_correct": correct,
            "acc_overall": round(correct / n * 100, 2) if n else None,
            "acc_answerable": round(sum(r["score"] for r in ans) / len(ans) * 100, 2) if ans else None,
            "n_answerable": len(ans),
            "acc_notanswerable": round(sum(r["score"] for r in na) / len(na) * 100, 2) if na else None,
            "n_notanswerable": len(na),
            "n_score_m1_parse": sum(1 for r in rows if r.get("score") == -1),
        }
        print(f"[qa] {arm}: {out['qa'][arm]}")

    json.dump(out, open(f"{T8}/metrics.json", "w"), indent=2, ensure_ascii=False)
    print("saved", f"{T8}/metrics.json")


if __name__ == "__main__":
    main()
