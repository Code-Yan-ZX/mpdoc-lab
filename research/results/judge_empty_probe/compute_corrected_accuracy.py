#!/usr/bin/env python3
"""Corrected accuracy on a fixed 1091-question denominator (user directive, 2026-10-10).

Rule: keep all 1091 samples. Only change score 1 -> 0 for rows where
  (a) GT is answerable (ground_truth != "Not answerable"), and
  (b) predicted_answer is empty/whitespace (missing key counts as empty), and
  (c) the judge gave score = 1.
score = -1 rows (judge output unparseable) are counted as incorrect and stay in
the denominator — same treatment as in the original reports. No API calls;
operates purely on the committed eval jsonl files.

Output: corrected_metrics.json (next to this script).
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = {
    "docmemo_r1": ("/home/yzx/doct/mpdoc-lab/research/results/T002/full_R1_eval_gpt41.jsonl", "DocMemo (T002 R1)"),
    "simpledoc_legacy_r2": ("/home/yzx/doct/mpdoc-lab/research/results/T002/full_R2_eval_gpt41.jsonl", "SimpleDoc+ legacy (T002 R2)"),
    "simpledoc_official_t003": ("/home/yzx/doct/mpdoc-lab/research/results/T003/sd_official_eval_gpt41.jsonl", "SimpleDoc official (T003)"),
}
N = 1091
out = {"denominator": N, "rule": "GT answerable & empty predicted_answer & score==1 -> score=0; no samples removed; score=-1 counted as incorrect"}
for key, (path, label) in FILES.items():
    rows = [json.loads(l) for l in open(path) if l.strip()]
    assert len(rows) == N, (path, len(rows))
    na = lambda r: r.get("is_notanswerable_gt", r.get("ground_truth", "").strip().lower() == "not answerable")
    before = sum(1 for r in rows if r["score"] == 1)
    flips = [r for r in rows
             if r["score"] == 1
             and str(r.get("predicted_answer", "")).strip() == ""
             and not na(r)]
    after = before - len(flips)
    out[key] = {
        "label": label,
        "eval_file": path,
        "n": len(rows),
        "correct_before": before,
        "acc_before_pct": round(before / N * 100, 2),
        "empty_pa_answerable_scored_1": len(flips),
        "correct_after": after,
        "acc_after_pct": round(after / N * 100, 2),
        "delta_pp": round(-len(flips) / N * 100, 2),
        "score_minus1": sum(1 for r in rows if r["score"] == -1),
        "pipeline_error_rows_missing_fields": sum(1 for r in rows if "predicted_answer" not in r),
        "flipped_items": [{"doc_id": r["doc_id"], "question": r["question"], "ground_truth": r["ground_truth"]} for r in flips],
    }
    print(f"{label}: {before}/1091={before/N*100:.2f}% -> {after}/1091={after/N*100:.2f}% ({out[key]['delta_pp']} pp, {len(flips)} flips)")

with open(os.path.join(HERE, "corrected_metrics.json"), "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("wrote", os.path.join(HERE, "corrected_metrics.json"))
