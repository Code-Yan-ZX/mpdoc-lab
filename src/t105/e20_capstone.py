"""T105 E20: AIRA capstone — joint binding and value acquisition.

Support-local operations with both binding and value uncertainty. Initial state: header and
row labels hidden, 50% of values observed. Policies:

  never          header only
  value_only     header + all values (never labels)
  binding_first  header + labels + support values
  AIRA           header; labels only if they reduce the answer set; then support values
  oracle         cheaper of labels+support or all values

Success = a unique known answer equal to gold. Cost = header (1) + labels (n_rows) + each
revealed value (1).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from itertools import islice
from pathlib import Path

sys.path.insert(0, ".")
from src.t105.common import instantiate, stable_seed  # noqa: E402
from src.t105.e2_binding import table_groups  # noqa: E402

OUT = Path("research/results/T105")
OPS = ("lookup", "diff", "compare")
MAX_CANDIDATES = 60


def same(a, b):
    try:
        return abs(float(a) - float(b)) <= 1e-9
    except Exception:
        return a == b


def answer_set(columns, target, query, obs, header_obs, labels_obs):
    """Return (set of known answers, has_unknown)."""
    if header_obs:
        cand_cols = [c for c in columns if c.header == target.header] or [target]
    else:
        cand_cols = columns

    if labels_obs:
        labels = target.labels
        row_lists = []
        for row in query.support:
            wanted = labels.get(row, "")
            row_lists.append([r for r in target.rows if labels.get(r, "") == wanted] or [row])
    else:
        row_lists = [list(target.rows)] * max(1, len(query.support))

    answers, unknown = set(), False
    if query.op == "lookup":
        rows = row_lists[0][:MAX_CANDIDATES]
        for col in cand_cols:
            for row in rows:
                value = obs[col.column_idx].get(row)
                if value is None:
                    unknown = True
                else:
                    answers.add(round(value, 9))
        return answers, unknown

    rows_a = row_lists[0][:MAX_CANDIDATES]
    rows_b = row_lists[1][:MAX_CANDIDATES]
    for col in cand_cols:
        for a in rows_a:
            for b in rows_b:
                if a == b:
                    continue
                va = obs[col.column_idx].get(a)
                vb = obs[col.column_idx].get(b)
                if va is None or vb is None:
                    unknown = True
                    continue
                answers.add(0 if va > vb else 1 if query.op == "compare" else None)
                if query.op == "compare":
                    answers.discard(None)
                # diff is not used here; compare only needs the decision.
    return {a for a in answers if a is not None}, unknown


def gold_decision(target, query):
    if query.op == "compare":
        a, b = query.support
        return 0 if target.values[a] > target.values[b] else 1
    return query.gold


def success(columns, target, query, obs, header_obs, labels_obs):
    answers, unknown = answer_set(columns, target, query, obs, header_obs, labels_obs)
    if len(answers) == 1 and not unknown:
        return same(next(iter(answers)), gold_decision(target, query))
    return False


def run_case(columns, target, op, seed):
    rng = random.Random(stable_seed(target.iid, op, seed, "cap"))
    query = instantiate(target, op)
    if query.op == "diff":
        return None
    gold = gold_decision(target, query)
    base_obs = {c.column_idx: {r: v for r, v in c.values.items() if rng.random() < 0.5}
                for c in columns}
    missing_cells = sum(len(c.values) - len(base_obs[c.column_idx]) for c in columns)
    label_cost = max(1, len(target.rows))

    def reveal_all(obs):
        obs = {k: dict(v) for k, v in obs.items()}
        for c in columns:
            obs[c.column_idx] = dict(c.values)
        return obs

    def reveal_support(obs):
        obs = {k: dict(v) for k, v in obs.items()}
        for c in columns:
            for row in query.support:
                if row in c.values:
                    obs[c.column_idx][row] = c.values[row]
        return obs

    def evaluate(policy):
        obs = {k: dict(v) for k, v in base_obs.items()}
        header_obs, labels_obs, cost, actions = False, False, 0, []
        if policy != "never_no_header":
            header_obs = True
            cost += 1
        if policy == "value_only":
            obs = reveal_all(obs)
            cost += missing_cells
        elif policy == "binding_first":
            labels_obs = True
            cost += label_cost
            obs = reveal_support(obs)
            cost += sum(1 for c in columns for r in query.support
                        if r in c.values and r not in base_obs[c.column_idx])
        elif policy == "AIRA":
            # Labels only if they reduce the answer set.
            before, _ = answer_set(columns, target, query, obs, header_obs, False)
            labels_obs = True
            after, _ = answer_set(columns, target, query, obs, header_obs, True)
            if len(after) < len(before) or not before:
                cost += label_cost
            else:
                labels_obs = False
            obs = reveal_support(obs)
            cost += sum(1 for c in columns for r in query.support
                        if r in c.values and r not in base_obs[c.column_idx])
        elif policy == "all":
            labels_obs = True
            cost += label_cost
            obs = reveal_all(obs)
            cost += missing_cells
        ok = success(columns, target, query, obs, header_obs, labels_obs)
        return {"success": int(ok), "cost": cost}

    def oracle():
        # Try labels+support and all-values; take the cheaper successful one.
        candidates = []
        for policy in ("binding_first", "value_only", "all"):
            result = evaluate(policy)
            if result["success"]:
                candidates.append(result)
        return min(candidates, key=lambda r: r["cost"]) if candidates else {"success": 0, "cost": 0}

    row = {"iid": target.iid, "op": op, "seed": seed, "gold": gold}
    for policy in ("value_only", "binding_first", "AIRA", "all"):
        row[policy] = evaluate(policy)
    row["oracle"] = oracle()
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-tables", type=int, default=600)
    parser.add_argument("--seeds", type=int, default=2)
    args = parser.parse_args()
    groups, n_inst = table_groups(min_values=8)
    rows = []
    for gi, columns in enumerate(groups):
        if gi >= args.max_tables:
            break
        for target in columns:
            for op in OPS:
                for seed in range(args.seeds):
                    result = run_case(columns, target, op, seed)
                    if result:
                        rows.append(result)
    with (OUT / "e20_capstone.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    summary = {}
    for op in OPS:
        sub = [r for r in rows if r["op"] == op]
        if not sub:
            continue
        summary[op] = {"n": len(sub)}
        for policy in ("value_only", "binding_first", "AIRA", "all", "oracle"):
            vals = [r[policy] for r in sub]
            summary[op][policy] = {
                "success": round(sum(v["success"] for v in vals) / len(vals), 4),
                "cost": round(sum(v["cost"] for v in vals) / len(vals), 2),
                "cost_on_success": round(sum(v["cost"] for v in vals if v["success"])
                                         / max(1, sum(v["success"] for v in vals)), 2),
            }
    (OUT / "e20_capstone_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()