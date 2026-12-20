"""T105 E4: influence-guided acquisition in a controlled partial-evidence setting.

Cells are revealed in contiguous row blocks (a stand-in for pages/table parts). A policy
sees only observed values, the query, the row scope and block membership; it never sees
the hidden values. We compare:

  never, always, random, row_order, support_first, influence_greedy, oracle.

The influence score is a Monte-Carlo value-of-information estimate: for each candidate
block, sample its missing cells from the observed values (block-local if available, else
global), and estimate the probability that the answer would change per revealed cell.

Metrics are ordering metrics: the number of revealed cells needed to first reach the gold
answer, and exact accuracy / relative error at fixed revelation budgets. This isolates
whether content-free influence ranks acquisition targets better than structure-blind
orders. It is a value-only simulation; binding competition is tested separately.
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
    execute,
    instantiate,
    iter_instances,
    same_answer,
    stable_seed,
)

OUT = Path("research/results/T105")
BLOCK = 4
INITIAL_RATE = 0.4
BUDGETS = (0.25, 0.5, 0.75, 1.0)
POLICIES = ("never", "always", "random", "row_order", "support_first",
            "influence_greedy", "rank_greedy", "max_greedy", "oracle")
MC_SAMPLES = 20


def make_blocks(rows, size=BLOCK):
    return [rows[i:i + size] for i in range(0, len(rows), size)]


def initial_observed(inst, query, rate, rng):
    observed = {}
    for row, value in inst.values.items():
        # Keep the support visible with probability rate as well; the reader does not
        # get a free look at the query cells.
        if rng.random() >= rate:
            observed[row] = value
    return observed


def reveal(observed, inst, block):
    for row in block:
        if row not in observed and row in inst.values:
            observed[row] = inst.values[row]
    return observed


def answer_of(query, observed):
    answer, status = execute(query, observed)
    return answer, status


def correct(query, answer, status):
    return status == "ok" and same_answer(answer, query.gold)


def numeric_error(query, answer, status):
    if status != "ok" or answer is None:
        return 1.0
    try:
        gold = float(query.gold)
        pred = float(answer)
        return abs(pred - gold) / max(1.0, abs(gold))
    except Exception:
        return 0.0 if same_answer(answer, query.gold) else 1.0


def mc_influence(inst, query, observed, block, rng, samples=MC_SAMPLES):
    missing = [row for row in block if row not in observed]
    if not missing:
        return 0.0
    base, base_status = answer_of(query, observed)
    base_known = base_status == "ok"
    local = [observed[row] for row in block if row in observed]
    pool = local if len(local) >= 3 else list(observed.values())
    if not pool:
        return 0.0
    signal = 0
    for _ in range(samples):
        sim = dict(observed)
        for row in missing:
            sim[row] = rng.choice(pool)
        answer, status = answer_of(query, sim)
        if not base_known:
            # The current answer is undetermined; value only resolution.
            if status == "ok":
                signal += 1
        elif status == "ok" and not same_answer(answer, base):
            signal += 1
    p_signal = signal / samples
    # Support completeness is part of the query, not hidden content: a block that
    # contains a missing support cell is necessary even if one step alone does not
    # resolve the answer (e.g. two-cell difference split across blocks).
    missing_support = [row for row in query.support if row not in observed]
    total_support = len(missing_support)
    support_here = sum(1 for row in missing_support if row in block)
    support_frac = support_here / total_support if total_support else 0.0
    return (p_signal + support_frac) / len(missing)


def block_support(block, query):
    return sum(1 for row in query.support if row in block)


def policy_block(policy, inst, query, observed, blocks, rng, history):
    candidates = [b for b in blocks if any(row not in observed for row in b)]
    if not candidates:
        return None
    if policy == "random":
        return rng.choice(candidates)
    if policy == "row_order":
        return min(candidates, key=lambda b: b[0])
    if policy == "support_first":
        with_support = [b for b in candidates if block_support(b, query)]
        if with_support:
            return min(with_support, key=lambda b: b[0])
        return min(candidates, key=lambda b: b[0])
    if policy == "influence_greedy":
        scored = [(mc_influence(inst, query, observed, b, rng), b) for b in candidates]
        scored.sort(key=lambda item: (-item[0], item[1][0]))
        return scored[0][1]
    if policy in ("rank_greedy", "max_greedy"):
        # Content-free structural prior: blocks whose observed values are high are more
        # likely to contain the pivotal value of an order statistic.
        global_mean = float(np.mean(list(observed.values()))) if observed else 0.0
        def stat(block):
            ov = [observed[r] for r in block if r in observed]
            if not ov:
                return global_mean
            return float(np.mean(ov)) if policy == "rank_greedy" else float(np.max(ov))
        return max(candidates, key=lambda b: (stat(b), -b[0]))
    if policy == "oracle":
        # Prefer a block whose revelation makes the answer correct; then any block that
        # changes the answer; never reveal when the current answer is already correct.
        restoring, changing = [], []
        for block in sorted(candidates, key=lambda b: b[0]):
            sim = dict(observed)
            reveal(sim, inst, block)
            answer, status = answer_of(query, sim)
            if correct(query, answer, status):
                restoring.append(block)
            elif status != "ok" or not same_answer(answer, answer_of(query, observed)[0]):
                changing.append(block)
        if restoring:
            return min(restoring, key=lambda b: len(b))
        if changing:
            return changing[0]
        return min(candidates, key=lambda b: b[0])
    raise ValueError(policy)


def run_policy(policy, inst, query, blocks, seed):
    rng = random.Random(seed)
    observed = initial_observed(inst, query, INITIAL_RATE, rng)
    total_missing = sum(1 for row in inst.values if row not in observed)
    initial_answer, initial_status = answer_of(query, observed)
    initial_correct = correct(query, initial_answer, initial_status)
    trace = []  # (revealed_cells, correct, rel_error, answer, status)
    revealed = 0
    trace.append((0, initial_correct, numeric_error(query, initial_answer, initial_status),
                  initial_answer, initial_status))
    if policy == "never":
        return summarize_trace(query, trace, total_missing, initial_correct, policy)
    if policy == "always":
        for block in blocks:
            reveal(observed, inst, block)
        revealed = total_missing
        answer, status = answer_of(query, observed)
        trace.append((revealed, correct(query, answer, status),
                      numeric_error(query, answer, status), answer, status))
        return summarize_trace(query, trace, total_missing, initial_correct, policy)
    guard = 0
    while True:
        guard += 1
        if policy == "oracle" and trace[-1][1]:
            break
        if guard > len(blocks) + 2:
            break
        block = policy_block(policy, inst, query, observed, blocks, rng, trace)
        if block is None:
            break
        before = len(observed)
        reveal(observed, inst, block)
        revealed += len(observed) - before
        answer, status = answer_of(query, observed)
        trace.append((revealed, correct(query, answer, status),
                      numeric_error(query, answer, status), answer, status))
        if revealed >= total_missing:
            break
    return summarize_trace(query, trace, total_missing, initial_correct, policy)


def summarize_trace(query, trace, total_missing, initial_correct, policy):
    # cost to first correct (cap at total missing; if never, total missing)
    cost = total_missing
    for revealed, ok, err, answer, status in trace:
        if ok:
            cost = revealed
            break
    # exact accuracy and relative error at budget fractions of total missing
    at = {}
    for frac in BUDGETS:
        limit = int(math.ceil(frac * total_missing))
        chosen = trace[0]
        for point in trace:
            if point[0] <= limit:
                chosen = point
            else:
                break
        at[str(frac)] = {
            "correct": int(bool(chosen[1])),
            "rel_error": round(float(chosen[2]), 6),
        }
    final = trace[-1]
    harmed = int(initial_correct and not final[1])
    fixed = int((not initial_correct) and final[1])
    return {
        "policy": policy,
        "initial_correct": int(initial_correct),
        "final_correct": int(bool(final[1])),
        "cost_to_correct": cost,
        "cost_frac": round(cost / total_missing, 4) if total_missing else 0.0,
        "harm": harmed,
        "fixed": fixed,
        "at": at,
        "total_missing": total_missing,
    }


def run(max_instances=1200, seeds=2, min_values=10):
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    rows = []
    n_inst = 0
    for inst in iter_instances(min_values=min_values):
        n_inst += 1
        if n_inst > max_instances:
            break
        blocks = make_blocks(inst.rows)
        if len(blocks) < 2:
            continue
        for op in OPS:
            try:
                query = instantiate(inst, op)
            except Exception:
                continue
            if query.gold is None:
                continue
            for seed in range(seeds):
                base = stable_seed(inst.iid, op, seed, "e4")
                for policy in POLICIES:
                    result = run_policy(policy, inst, query, blocks, base + 17 * seed)
                    result.update({"iid": inst.iid, "op": op, "seed": seed})
                    rows.append(result)
        if n_inst % 200 == 0:
            print(f"instances={n_inst} rows={len(rows)} elapsed={time.time()-started:.1f}s",
                  flush=True)
    with (OUT / "e4_acquisition.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    summary = summarize(rows, n_inst, time.time() - started, seeds)
    (OUT / "e4_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["by_operation"], indent=2))


def summarize(rows, n_inst, elapsed, seeds):
    by_op = {}
    for op in OPS:
        selected = [r for r in rows if r["op"] == op]
        if not selected:
            continue
        entry = {"n": len(selected)}
        for policy in POLICIES:
            sub = [r for r in selected if r["policy"] == policy]
            if not sub:
                continue
            entry[policy] = {
                "initial_correct": round(float(np.mean([r["initial_correct"] for r in sub])), 4),
                "final_correct": round(float(np.mean([r["final_correct"] for r in sub])), 4),
                "cost_frac": round(float(np.mean([r["cost_frac"] for r in sub])), 4),
                "harm": round(float(np.mean([r["harm"] for r in sub])), 4),
                "fixed": round(float(np.mean([r["fixed"] for r in sub])), 4),
                "at": {
                    frac: {
                        "correct": round(float(np.mean([r["at"][frac]["correct"] for r in sub])), 4),
                        "rel_error": round(float(np.mean([r["at"][frac]["rel_error"] for r in sub])), 4),
                    }
                    for frac in map(str, BUDGETS)
                },
            }
        by_op[op] = entry
    return {"experiment": "T105 E4 influence-guided acquisition",
            "instances": n_inst, "seeds": seeds, "block": BLOCK,
            "initial_rate": INITIAL_RATE, "budgets": list(BUDGETS),
            "mc_samples": MC_SAMPLES, "elapsed_sec": round(elapsed, 1),
            "by_operation": by_op}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-instances", type=int, default=1200)
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--min-values", type=int, default=10)
    args = parser.parse_args()
    run(max_instances=args.max_instances, seeds=args.seeds, min_values=args.min_values)


if __name__ == "__main__":
    main()