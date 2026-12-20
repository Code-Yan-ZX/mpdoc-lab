"""T105 E6: binding acquisition policy on natural table structures.

Values are complete; binding evidence is hidden. The policy is sequential and
influence-based:

  1. reveal the column header (cost 1) because it is cheap and every operation needs it;
  2. if the answer set is still not a singleton, reveal row labels only if they reduce the
     answer set (influence > 0), otherwise stop/abstain;
  3. stop when the answer set is a singleton containing the gold answer, or when no
     available binding action has positive influence.

Baselines: header only, both always, labels first, and an oracle that picks the cheapest
subset of {header, labels} yielding a unique correct answer. This tests the "what to
acquire and when to stop" decision on 1,400 natural tables rather than synthetic grids.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from src.t105.common import OPS  # noqa: E402
from src.t105.e2_binding import answer_set_for, table_groups  # noqa: E402

OUT = Path("research/results/T105")
BINDING_OPS = ("lookup", "diff", "ratio", "compare", "max", "top2diff", "sum", "mean", "count")
COND = {"none": "none", "header": "labels_only", "labels": "header_only", "both": "full"}


def unique_correct(answers, gold):
    if gold is None or not answers:
        return False
    return len(answers) == 1 and round(gold, 9) in answers


def evaluate_case(columns, target, op):
    states = {}
    for name, cond in COND.items():
        answers, count, gold, meta = answer_set_for(columns, target, op, cond)
        states[name] = {
            "size": len(answers) if answers else None,
            "unique_correct": unique_correct(answers, gold),
            "gold": gold,
        }
    if states["both"]["gold"] is None:
        return None
    gold = states["both"]["gold"]
    n_rows = len(target.rows)
    header_cost, label_cost = 1, max(1, n_rows)

    # Sequential influence policy.
    actions, cost, success = [], 0, False
    if states["none"]["unique_correct"]:
        success = True
    else:
        actions.append("header"); cost += header_cost
        if states["header"]["unique_correct"]:
            success = True
        else:
            # Does revealing labels reduce the answer set from the header state?
            if states["labels"]["size"] is not None and states["header"]["size"] is not None:
                reduction = states["header"]["size"] - states["both"]["size"]
            else:
                reduction = 0
            if reduction > 0:
                actions.append("labels"); cost += label_cost
                success = states["both"]["unique_correct"]
    policy = {"success": int(success), "cost": cost, "actions": actions,
              "wasted": int((not success) and cost > 0)}

    baselines = {}
    baselines["header_only"] = {
        "success": int(states["header"]["unique_correct"]),
        "cost": header_cost,
        "wasted": int((not states["header"]["unique_correct"]) and header_cost > 0),
    }
    baselines["both"] = {
        "success": int(states["both"]["unique_correct"]),
        "cost": header_cost + label_cost,
        "wasted": int((not states["both"]["unique_correct"]) and (header_cost + label_cost) > 0),
    }
    baselines["labels_first"] = {
        "success": int(states["labels"]["unique_correct"] or (
            states["labels"]["size"] is not None and states["both"]["unique_correct"])),
        "cost": label_cost + (0 if states["labels"]["unique_correct"] else header_cost),
    }
    # Oracle: cheapest subset that yields a unique correct answer.
    subsets = {
        "header": (header_cost, states["header"]["unique_correct"]),
        "labels": (label_cost, states["labels"]["unique_correct"]),
        "both": (header_cost + label_cost, states["both"]["unique_correct"]),
    }
    feasible = [(c, name) for name, (c, ok) in subsets.items() if ok]
    if feasible:
        oc, on = min(feasible)
        oracle = {"success": 1, "cost": oc, "subset": on}
    else:
        oracle = {"success": 0, "cost": 0, "subset": None}

    return {
        "doc": target.doc_id, "op": op, "n_rows": n_rows,
        "sizes": {k: v["size"] for k, v in states.items()},
        "policy": policy, "baselines": baselines, "oracle": oracle,
    }


def run(limit=None, min_values=8, max_tables=1500):
    groups, n_inst = table_groups(limit=limit, min_values=min_values)
    started = time.time()
    rows = []
    for gi, columns in enumerate(groups):
        if gi >= max_tables:
            break
        for target in columns:
            for op in BINDING_OPS:
                result = evaluate_case(columns, target, op)
                if result:
                    rows.append(result)
        if gi % 200 == 0:
            print(f"tables={gi} cases={len(rows)} elapsed={time.time()-started:.1f}s",
                  flush=True)
    with (OUT / "e6_binding_policy.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    summary = summarize(rows, n_inst, len(groups), time.time() - started)
    (OUT / "e6_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["by_operation"], indent=2))


def summarize(rows, n_inst, n_tables, elapsed):
    by_op = {}
    for op in BINDING_OPS:
        sub = [r for r in rows if r["op"] == op]
        if not sub:
            continue
        oracle_cost = np.mean([r["oracle"]["cost"] for r in sub if r["oracle"]["success"]])
        entry = {
            "n": len(sub),
            "oracle_success": round(float(np.mean([r["oracle"]["success"] for r in sub])), 4),
            "oracle_cost_on_success": round(float(oracle_cost), 2),
            "policy_success": round(float(np.mean([r["policy"]["success"] for r in sub])), 4),
            "policy_cost": round(float(np.mean([r["policy"]["cost"] for r in sub])), 2),
            "policy_cost_on_success": round(float(np.mean(
                [r["policy"]["cost"] for r in sub if r["policy"]["success"]])), 2)
            if any(r["policy"]["success"] for r in sub) else None,
            "policy_wasted": round(float(np.mean([r["policy"]["wasted"] for r in sub])), 4),
            "policy_label_rate": round(float(np.mean(
                ["labels" in r["policy"]["actions"] for r in sub])), 4),
        }
        for name in ("header_only", "both", "labels_first"):
            entry[name] = {
                "success": round(float(np.mean([r["baselines"][name]["success"] for r in sub])), 4),
                "cost": round(float(np.mean([r["baselines"][name]["cost"] for r in sub])), 2),
                "wasted": round(float(np.mean([r["baselines"][name].get("wasted", 0)
                                               for r in sub])), 4),
            }
        by_op[op] = entry
    return {"experiment": "T105 E6 binding acquisition policy",
            "cases": len(rows), "instances": n_inst, "tables": n_tables,
            "elapsed_sec": round(elapsed, 1), "by_operation": by_op}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--min-values", type=int, default=8)
    parser.add_argument("--max-tables", type=int, default=1500)
    args = parser.parse_args()
    run(limit=args.limit, min_values=args.min_values, max_tables=args.max_tables)


if __name__ == "__main__":
    main()