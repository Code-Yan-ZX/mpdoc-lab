#!/usr/bin/env python3
"""Build legacy-format samples.json for MMLongBench-Doc from the official parquet.

Source: yubo2333/MMLongBench-Doc (data/train-00000-of-00001.parquet)
Output schema (legacy): list of {doc_id, doc_type, question, answer, evidence_pages, answer_format}
- `answer` keeps "Not answerable" verbatim for the 244 unanswerable questions.
- `evidence_pages` is parsed to a list of 1-indexed ints.
"""
import argparse
import ast
import json
import sys

import pyarrow.parquet as pq


def parse_pages(raw):
    if isinstance(raw, list):
        return [int(p) for p in raw]
    try:
        val = ast.literal_eval(raw)
        return [int(p) for p in val]
    except Exception:
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="/home/yzx/doct/artifacts/datasets/MMLongBench-Doc/data/train-00000-of-00001.parquet")
    ap.add_argument("--output_file", default="/home/yzx/doct/artifacts/data/MMLongBench/samples.json")
    args = ap.parse_args()

    table = pq.read_table(args.parquet)
    rows = table.to_pylist()
    samples = []
    for r in rows:
        answer = (r.get("answer") or "").strip()
        samples.append({
            "doc_id": r["doc_id"],
            "doc_type": r.get("doc_type", ""),
            "question": r["question"],
            "answer": answer,
            "evidence_pages": parse_pages(r.get("evidence_pages", "[]")),
            "answer_format": r.get("answer_format", ""),
        })
    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=1)
    n_na = sum(1 for s in samples if s["answer"] == "Not answerable")
    print(f"wrote {len(samples)} samples ({n_na} 'Not answerable', "
          f"{len({s['doc_id'] for s in samples})} unique docs) -> {args.output_file}")


if __name__ == "__main__":
    main()
