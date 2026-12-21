"""T105 E52: a hybrid router on a mixed benchmark (160 general + 25 financial).

The fair comparisons are complementary: DocLens wins general semantic QA (112/160), the
typed compiler wins financial 10-K (24/25 vs DocLens-style 3/25). This experiment builds the
mixed set and evaluates a router that sends typed financial questions to the compiler and
everything else to the semantic arm (DocLens scores for the 160; DocLens-style scores for
the financial 25).

Baselines: semantic arm on all 185; compiler on all 185; our general policy on all 185.
Routers: oracle (subset membership) and a doc+keyword rule (10-K + ratio vocabulary).
Document-clustered bootstrap over the union.

Outputs: research/results/T105/e52_hybrid_router.json
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path("research/results/T105")
ROOT = Path("research/results/T104")
KEYWORDS = re.compile(
    r"ratio|margin|turnover|return on|\broa\b|\broe\b|debt|equity|cash flow|ebitda|"
    r"capitalization|tax rate|\bdpo\b|asset|liabilit|inventory|receivable|payable",
    re.I)


def norm(text):
    return re.sub(r"\s+", " ", str(text or "").lower()).strip()


def main():
    # General 160: DocLens scores.
    general = []
    for line in open("research/results/T049/judgments.jsonl"):
        row = json.loads(line)
        if row["arm"] == "B_doclens" and row["split"] == "formal":
            rj = row.get("raw_judgment") or {}
            general.append({"doc": rj.get("doc_id") or "unknown", "question": rj.get("question"),
                            "subset": "general",
                            "semantic_correct": bool(row.get("score"))})
    # Financial 25: DocLens-style vs compiler.
    doclens_style = [json.loads(line) for line in
                     open(OUT / "e51_fin_doclens_style_judge_resolved.jsonl")]
    compiler = []
    for name in ("fin_auto_dev_gpt6luna.jsonl", "fin_holdout_gpt6luna.jsonl"):
        compiler.extend(json.loads(line) for line in open(ROOT / name))
    financial = []
    for i, row in enumerate(doclens_style):
        financial.append({"doc": row["doc_id"], "question": row["question"],
                          "subset": "financial",
                          "semantic_correct": bool(row.get("score")),
                          "typed_correct": bool(compiler[i].get("score"))})
    for row in general:
        row["typed_correct"] = False
    rows = general + financial
    # Router.
    def keyword_route(row):
        doc = str(row["doc"]).upper()
        is_10k = "10K" in doc or "10-K" in doc
        return "typed" if is_10k and KEYWORDS.search(row["question"] or "") else "semantic"
    for row in rows:
        row["oracle_arm"] = "typed" if row["subset"] == "financial" else "semantic"
        row["keyword_arm"] = keyword_route(row)
        row["oracle_correct"] = (row["typed_correct"] if row["oracle_arm"] == "typed"
                                 else row["semantic_correct"])
        row["keyword_correct"] = (row["typed_correct"] if row["keyword_arm"] == "typed"
                                  else row["semantic_correct"])
    n = len(rows)
    result = {
        "n": n,
        "general": len(general),
        "financial": len(financial),
        "semantic_all_correct": sum(bool(r["semantic_correct"]) for r in rows),
        "typed_all_correct": sum(bool(r.get("typed_correct")) for r in rows),
        "oracle_router_correct": sum(bool(r["oracle_correct"]) for r in rows),
        "keyword_router_correct": sum(bool(r["keyword_correct"]) for r in rows),
        "keyword_typed_financial": sum(
            1 for r in financial if r["keyword_arm"] == "typed"),
        "keyword_typed_general": sum(
            1 for r in general if r["keyword_arm"] == "typed"),
    }
    result["semantic_all_accuracy"] = round(result["semantic_all_correct"] / n, 4)
    result["typed_all_accuracy"] = round(result["typed_all_correct"] / n, 4)
    result["oracle_router_accuracy"] = round(result["oracle_router_correct"] / n, 4)
    result["keyword_router_accuracy"] = round(result["keyword_router_correct"] / n, 4)
    # Document-clustered bootstrap: hybrid - semantic arm.
    by_doc = defaultdict(list)
    for r in rows:
        by_doc[r["doc"] or "unknown"].append(
            int(r["oracle_correct"]) - int(bool(r["semantic_correct"])))
    docs = sorted(by_doc)
    rng = np.random.default_rng(0)
    vals = []
    for _ in range(4000):
        pick = rng.integers(0, len(docs), len(docs))
        vals.append(float(np.concatenate([by_doc[docs[i]] for i in pick]).mean()))
    result["documents"] = len(docs)
    result["hybrid_minus_semantic"] = round(float(np.mean(
        [np.mean(v) for v in by_doc.values()])), 4)
    result["hybrid_minus_semantic_ci95"] = [
        round(float(np.quantile(vals, .025)), 4),
        round(float(np.quantile(vals, .975)), 4)]
    (OUT / "e52_hybrid_router.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()