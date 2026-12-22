"""Load exact rows for a qids file from the S1 binding benchmark (no case caps)."""
from __future__ import annotations

import json
from pathlib import Path

T107 = Path("research/results/T107")


def rows_for_qids(qids_file):
    order = json.load(open(qids_file))["qids"]
    idx = {q: i for i, q in enumerate(order)}
    rows = [json.loads(line) for line in open(T107 / "s1_binding_rows.jsonl")]
    rows = [r for r in rows if r.get("clean") and r["qid"] in idx]
    rows.sort(key=lambda r: idx[r["qid"]])
    return rows
