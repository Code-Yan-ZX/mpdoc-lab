"""T105 natural-family denominators for PubTables-QA v3.

A transparent regex taxonomy of the 2,086 questions, with the overlap against the T104
per-question result files. This is a validity check, not a new method: it states how much of
each operation family the natural results cover.

Categories:
  order_stat    largest vs second-largest difference/ratio
  order_range   largest vs smallest/minimum difference/ratio
  simple_sum    total/sum of all values in a column, no condition
  filtered_sum  total/sum with a condition (at least, where, only those, ...)
  row_cell      difference/ratio between named rows
  count_rows    how many rows / number of rows
  mean          average/mean
  other
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path("research/results/T104")
OUT = Path("research/results/T105")
COND = re.compile(r"at least|at most|greater than|less than|where|only those|whose|filter|"
                  r"for the rows|for rows|among|excluding|includ")


def category(q):
    s = q["question"].lower()
    if ("second-largest" in s or "second largest" in s or "second-highest" in s) and (
            "difference" in s or "ratio" in s):
        return "order_stat"
    if ("largest" in s and ("smallest" in s or "minimum" in s or "lowest" in s)) and (
            "difference" in s or "ratio" in s):
        return "order_range"
    if re.search(r"\b(total|sum|combined total)\b", s):
        if COND.search(s):
            return "filtered_sum"
        if re.search(r"\b(all|entire|across|visible|both pages|multi-page)\b", s):
            return "simple_sum"
        return "sum_other"
    if re.search(r"how many rows|number of rows|count of rows", s):
        return "count_rows"
    if re.search(r"average|mean", s):
        return "mean"
    if re.search(r"difference between|ratio of", s):
        return "row_cell"
    return "other"


def main():
    questions = [json.loads(line) for line in
                 open(Path("research/results/T097/pubtables_qa_v3_test.jsonl"))]
    # Fall back to the local copy if T097 is absent.
    if not questions:
        questions = [json.loads(line) for line in
                     open("/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/data/test.jsonl")]
    counts = Counter(category(q) for q in questions)
    docs = {c: len({q["doc_id"] for q in questions if category(q) == c})
            for c in counts}
    files = {
        "order_stat": "pubtables_extremes.json",
        "simple_sum": "pubtables_sum_policy40.json",
        "row_cell": "pubtables_cell_full.json",
        "filtered_sum": "pubtables_filtered2.json",
    }
    overlap = {}
    for cat, name in files.items():
        path = ROOT / name
        if not path.exists():
            continue
        qids = {r["qid"] for r in json.load(open(path))}
        family = [q for q in questions if category(q) == cat]
        overlap[cat] = {
            "file": name,
            "file_rows": len(qids),
            "family_questions": len(family),
            "family_docs": len({q["doc_id"] for q in family}),
            "in_file": sum(1 for q in family if q["qid"] in qids),
        }
    pdf_dir = Path("/DataDisk2/yzx/doct/artifacts/T104/pubtables_pdfs")
    clean = {}
    for cat in counts:
        sub = [q for q in questions if category(q) == cat
               and (pdf_dir / (q["doc_id"] + ".pdf")).exists()
               and re.fullmatch(r"-?\d+(?:\.\d+)?", str(q["answer"]).strip())
               and not (cat == "simple_sum" and COND.search(q["question"].lower()))]
        clean[cat] = {"questions": len(sub),
                      "docs": len({q["doc_id"] for q in sub})}
    result = {
        "questions": len(questions),
        "clean_with_pdf_and_numeric": clean,
        "documents": len({q["doc_id"] for q in questions}),
        "categories": dict(counts),
        "category_docs": docs,
        "overlap": overlap,
        "note": "Regex taxonomy; T104 candidate sets use additional evidence-page and "
                "numeric-answer filters, so 'in_file' is a lower bound on what the files "
                "contain, and the family counts are upper bounds on the clean operation.",
    }
    (OUT / "natural_denominators.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()