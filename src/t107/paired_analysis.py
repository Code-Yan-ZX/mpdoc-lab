"""T107 paired method comparison on the common dev sample.

Reads resumable method outputs (E1 direct text, E3 program compiler, E4 VLM) and compares
answer accuracy on identical questions with McNemar exact tests and document-cluster
bootstrap 95% CIs for the paired accuracy difference.

Run: python -m src.t107.paired_analysis
"""
from __future__ import annotations

import collections
import json
import math
import random
from pathlib import Path

T107 = Path("research/results/T107")


def load_results(name):
    path = T107 / name
    out = {}
    if not path.exists():
        return out
    for line in open(path):
        try:
            row = json.loads(line)
        except Exception:
            continue
        if "qid" not in row:
            continue
        if "answer_ok" in row:
            out[row["qid"]] = row
    return out


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def cluster_ci(rows, n_boot=5000, seed=0):
    """Paired accuracy difference bootstrap over documents."""
    by_doc = collections.defaultdict(list)
    for r in rows:
        by_doc[r["doc"]].append(r)
    docs = list(by_doc)
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        sample = [by_doc[docs[rng.randrange(len(docs))]] for _ in range(len(docs))]
        flat = [r for doc_rows in sample for r in doc_rows]
        if not flat:
            continue
        diffs.append(sum(r["a"] - r["b"] for r in flat) / len(flat))
    diffs.sort()
    if not diffs:
        return None
    return [round(diffs[int(0.025 * len(diffs))], 4),
            round(diffs[min(len(diffs) - 1, int(0.975 * len(diffs)))], 4)]


def main():
    common = json.load(open(T107 / "common_dev_60.json"))["qids"]
    e3 = load_results("e3_program_compiler.jsonl")
    e1 = load_results("e1_llm_binding.jsonl")
    e4 = load_results("e4_vlm_baseline.jsonl")
    # E1 rescore (revised gold) provides answer_ok in the original row; keep as is.
    methods = {"e3_program": e3, "e1_direct": e1, "e4_vlm": e4}
    summary = {"common_n": len(common), "methods": {}, "paired": {}}
    for name, res in methods.items():
        present = [q for q in common if q in res and res[q].get("answer_ok") is not None]
        ok = sum(res[q]["answer_ok"] is True for q in present)
        summary["methods"][name] = {
            "n_present": len(present), "n_scored": len(present), "answer_ok": ok,
            "accuracy": round(ok / len(present), 4) if present else None,
        }
    pairs = [("e3_program", "e1_direct"), ("e3_program", "e4_vlm"),
             ("e1_direct", "e4_vlm")]
    for a_name, b_name in pairs:
        ra, rb = methods[a_name], methods[b_name]
        common_q = [q for q in common if q in ra and q in rb
                    and ra[q].get("answer_ok") is not None
                    and rb[q].get("answer_ok") is not None]
        if not common_q:
            continue
        rows, wins, losses = [], 0, 0
        for q in common_q:
            a = bool(ra[q]["answer_ok"])
            b = bool(rb[q]["answer_ok"])
            rows.append({"qid": q, "doc": ra[q].get("doc") or rb[q].get("doc"),
                         "a": int(a), "b": int(b)})
            wins += int(a and not b)
            losses += int(b and not a)
        summary["paired"][f"{a_name}_vs_{b_name}"] = {
            "n": len(common_q), "a_ok": sum(r["a"] for r in rows),
            "b_ok": sum(r["b"] for r in rows),
            "wins": wins, "losses": losses,
            "diff": round((sum(r["a"] - r["b"] for r in rows)) / len(rows), 4),
            "mcnemar_p": round(mcnemar_exact(wins, losses), 4),
            "doc_cluster_ci": cluster_ci(rows),
        }
    (T107 / "paired_analysis.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()