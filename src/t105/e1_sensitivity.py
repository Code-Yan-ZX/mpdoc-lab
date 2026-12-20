"""T105 E1: controlled sensitivity to evidence deletion under perfect binding.

For every numeric column instance and operation family, instantiate one query with fixed
row identities, then delete cells independently at controlled rates. A perfect executor
recomputes the answer from the observed cells. We measure:

  * answer-change rate (the sensitivity law),
  * exact / unknown / wrong rates,
  * the single-deletion influence cardinality k (how many individual cells matter).

Outputs are aggregated by document so the bootstrap can cluster by document.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from src.t105.common import (  # noqa: E402
    OPS,
    analytic_change_probability,
    delete_mask,
    execute,
    instantiate,
    iter_instances,
    load_file_manifest,
    same_answer,
    single_deletion_influence,
    stable_seed,
)

OUT = Path("research/results/T105")
RATES = (0.0, 0.05, 0.1, 0.2, 0.35, 0.5)
MASKS = 5


def run(limit: int | None = None, min_values: int = 8) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    manifest = load_file_manifest()
    (OUT / "corpus_manifest.json").write_text(
        json.dumps(
            {"files": len(manifest), "bytes": sum(m["bytes"] for m in manifest),
             "sha256_joined": __import__("hashlib").sha256(
                 "".join(m["sha256"] for m in manifest).encode()).hexdigest(),
             "entries": manifest},
            indent=1,
        )
        + "\n"
    )
    print(f"corpus files={len(manifest)}", flush=True)

    # per-document aggregates: doc -> op -> rate -> [n, changed, unknown, wrong, exact]
    stats: dict[str, dict[str, dict[float, Counter]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(Counter))
    )
    influence: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    instances = 0
    for inst in iter_instances(min_values=min_values):
        if limit is not None and instances >= limit:
            break
        instances += 1
        doc = inst.doc_id
        for op in OPS:
            try:
                query = instantiate(inst, op)
            except Exception:
                continue
            if query.gold is None:
                continue
            inf = single_deletion_influence(inst, query)
            influence[doc][op]["n"] += inf["n"]
            influence[doc][op]["critical"] += inf["critical"]
            influence[doc][op]["instances"] += 1
            for rate in RATES:
                for mask in range(MASKS):
                    rng = random.Random(stable_seed(inst.iid, op, rate, mask))
                    observed = delete_mask(inst, rate, rng)
                    answer, status = execute(query, observed)
                    cell = stats[doc][op][rate]
                    cell["n"] += 1
                    cell["pred_sum"] += analytic_change_probability(inf["critical"], rate)
                    cell["pred_n"] += 1
                    if status != "ok":
                        cell["unknown"] += 1
                        cell["changed"] += 1
                    elif same_answer(answer, query.gold):
                        cell["exact"] += 1
                    else:
                        cell["wrong"] += 1
                        cell["changed"] += 1
        if instances % 500 == 0:
            print(f"instances={instances} elapsed={time.time()-started:.1f}s", flush=True)

    rows = []
    for doc, by_op in stats.items():
        for op, by_rate in by_op.items():
            for rate, cell in by_rate.items():
                rows.append(
                    {"doc": doc, "op": op, "rate": rate,
                     "n": cell["n"], "changed": cell["changed"],
                     "unknown": cell["unknown"], "wrong": cell["wrong"],
                     "exact": cell["exact"],
                     "pred_sum": cell["pred_sum"], "pred_n": cell["pred_n"]}
                )
    with (OUT / "e1_sensitivity_by_doc.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")

    inf_rows = []
    for doc, by_op in influence.items():
        for op, cell in by_op.items():
            if cell["instances"]:
                inf_rows.append({"doc": doc, "op": op, **dict(cell)})
    with (OUT / "e1_influence_by_doc.jsonl").open("w") as stream:
        for row in inf_rows:
            stream.write(json.dumps(row) + "\n")

    summary = summarize(rows, inf_rows, instances, len(manifest), time.time() - started)
    (OUT / "e1_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "by_operation"}, indent=2))
    print(json.dumps(summary["by_operation"], indent=2))


def _bootstrap_ratio(values: np.ndarray, draws: int = 2000, seed: int = 0):
    """values: (n_docs, 2) columns [success, total]; cluster bootstrap over docs."""
    if len(values) == 0 or values[:, 1].sum() == 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(draws, len(values)))
    sampled = values[idx]
    totals = sampled[:, :, 1].sum(axis=1)
    ratios = sampled[:, :, 0].sum(axis=1) / np.maximum(totals, 1)
    return [round(float(np.quantile(ratios, 0.025)) * 100, 3),
            round(float(np.quantile(ratios, 0.975)) * 100, 3)]


def summarize(rows, inf_rows, instances, n_files, elapsed):
    by_op = {}
    docs = sorted({row["doc"] for row in rows})
    doc_index = {doc: i for i, doc in enumerate(docs)}
    # Influence cardinality per op.
    influence = {}
    for op in OPS:
        n = critical = insts = 0
        for row in inf_rows:
            if row["op"] == op:
                n += row["n"]
                critical += row["critical"]
                insts += row["instances"]
        influence[op] = {
            "instances": insts,
            "cells": n,
            "critical_cells": critical,
            "mean_critical": round(critical / insts, 4) if insts else None,
            "influence_fraction": round(critical / n, 4) if n else None,
        }
    for op in OPS:
        per_rate = {}
        for rate in RATES:
            selected = [row for row in rows if row["op"] == op and abs(row["rate"] - rate) < 1e-12]
            if not selected:
                continue
            arr = np.zeros((len(docs), 2), dtype=np.float64)
            for row in selected:
                i = doc_index[row["doc"]]
                arr[i, 0] += row["changed"]
                arr[i, 1] += row["n"]
            total = int(arr[:, 1].sum())
            changed = int(arr[:, 0].sum())
            ci = _bootstrap_ratio(arr)
            mean_changed = changed / total if total else None
            mean_k = influence[op]["mean_critical"]
            predicted = analytic_change_probability(mean_k, rate) if mean_k is not None else None
            pred_num = sum(row["pred_sum"] for row in selected)
            pred_den = sum(row["pred_n"] for row in selected)
            predicted_instance = pred_num / pred_den if pred_den else None
            per_rate[str(rate)] = {
                "n": total,
                "changed": changed,
                "change_rate": round(mean_changed, 4) if mean_changed is not None else None,
                "change_ci95": ci,
                "unknown": sum(row["unknown"] for row in selected),
                "wrong": sum(row["wrong"] for row in selected),
                "exact": sum(row["exact"] for row in selected),
                "analytic_prediction": round(predicted, 4) if predicted is not None else None,
                "analytic_instance_mean": round(predicted_instance, 4) if predicted_instance is not None else None,
            }
        by_op[op] = {"influence": influence[op], "rates": per_rate}
    return {
        "experiment": "T105 E1 controlled deletion sensitivity",
        "instances": instances,
        "corpus_files": n_files,
        "docs": len(docs),
        "rates": list(RATES),
        "masks": MASKS,
        "elapsed_sec": round(elapsed, 1),
        "by_operation": by_op,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--min-values", type=int, default=8)
    args = parser.parse_args()
    run(limit=args.limit, min_values=args.min_values)


if __name__ == "__main__":
    main()