"""Convert FinQA gold programs to the T107 typed program schema for training a learned
program inducer.

Only single-operation divide/subtract programs whose two operands map uniquely to table
cells are kept (same column -> ratio/diff; same row -> ratio_row/diff_row). Each converted
program is executed with program_exec.execute and must reproduce FinQA's exe_ans.

Outputs: research/results/T107/finqa_convert_{train,dev}.jsonl and summary json.
Run: python -m src.t107.finqa_convert
"""
from __future__ import annotations

import collections
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, ".")

from src.t107.program_exec import execute, parse_cell_number  # noqa: E402

T107 = Path("research/results/T107")
FINQA = Path("/DataDisk1/yzx/doct/artifacts/T107/finqa")


def num_from_arg(arg):
    a = arg.strip().replace(",", "")
    pct = "%" in a
    a = a.replace("%", "").replace("$", "")
    try:
        v = float(a)
    except Exception:
        return None
    return v / 100.0 if pct else v


def find_cell(table, rows_hint, target):
    hits = []
    for r in range(1, len(table)):
        if rows_hint and r not in rows_hint:
            continue
        for c in range(len(table[r])):
            v = parse_cell_number(table[r][c])
            if v is None:
                continue
            for cand in (v, v / 100.0):
                if abs(cand - target) <= max(1e-6, 1e-4 * abs(target)):
                    hits.append((r, c))
    return hits


def close(a, b):
    if a is None or b is None:
        return False
    try:
        a, b = float(a), float(b)
    except Exception:
        return False
    if abs(a - b) <= 1e-3 * max(1.0, abs(b)):
        return True
    return abs(a * 100 - b) <= 1e-3 * max(1.0, abs(b))


def convert_split(name):
    data = json.load(open(FINQA / f"{name}.json"))
    out, stats = [], collections.Counter()
    for x in data:
        qa = x["qa"]
        prog = qa.get("program") or ""
        calls = re.findall(r"(\w+)\(([^()]*)\)", prog)
        stats["total"] += 1
        if len(calls) != 1:
            stats["multi_step"] += 1
            continue
        op, args_str = calls[0]
        args = [a.strip() for a in args_str.split(",")]
        if op not in ("divide", "subtract") or len(args) != 2:
            stats["other_op"] += 1
            continue
        if any(a.startswith(("#", "const_")) for a in args):
            stats["ref_arg"] += 1
            continue
        n0, n1 = num_from_arg(args[0]), num_from_arg(args[1])
        if n0 is None or n1 is None:
            stats["arg_parse"] += 1
            continue
        table = x["table"]
        rows_hint = {int(m.group(1)) for k in (qa.get("gold_inds") or {})
                     if (m := re.match(r"table_(\d+)$", k)) and 1 <= int(m.group(1)) < len(table)}
        h0 = find_cell(table, rows_hint, n0)
        h1 = find_cell(table, rows_hint, n1)
        if len(h0) != 1 or len(h1) != 1:
            stats["ambiguous_or_missing"] += 1
            continue
        (r0, c0), (r1, c1) = h0[0], h1[0]
        if r0 == r1 and c0 == c1:
            stats["same_cell"] += 1
            continue
        if c0 == c1 and r0 != r1:
            if op == "divide":
                program = {"op": "ratio", "table": 1, "column": f"c{c0}",
                           "row_a": f"r{r0}", "row_b": f"r{r1}"}
            else:
                program = {"op": "diff", "table": 1, "column": f"c{c0}",
                           "row_a": f"r{r0}", "row_b": f"r{r1}"}
            stats["same_col"] += 1
        elif r0 == r1 and c0 != c1:
            if op == "divide":
                program = {"op": "ratio_row", "table": 1, "column_a": f"c{c0}",
                           "column_b": f"c{c1}", "row": f"r{r0}"}
            else:
                program = {"op": "diff_row", "table": 1, "column_a": f"c{c0}",
                           "column_b": f"c{c1}", "row": f"r{r0}"}
            stats["same_row"] += 1
        else:
            stats["diagonal"] += 1
            continue
        grid = {"grid_con": table, "original_markup": ""}
        res = execute(program, [grid])
        if not close(res.get("value"), qa.get("exe_ans")):
            stats["verify_fail"] += 1
            continue
        stats["kept"] += 1
        out.append({
            "qid": x.get("id", f"{name}_{len(out)}"), "question": qa["question"],
            "grid": table, "program": program, "answer": qa.get("exe_ans"),
            "exe_ans": qa.get("exe_ans"), "op": program["op"],
            "value": res.get("value"),
        })
    return out, stats


def main():
    for split in ("train", "dev"):
        out, stats = convert_split(split)
        with (T107 / f"finqa_convert_{split}.jsonl").open("w") as fh:
            for r in out:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        (T107 / f"finqa_convert_{split}_summary.json").write_text(
            json.dumps(dict(stats), indent=1) + "\n")
        print(split, dict(stats), "ops", collections.Counter(r["op"] for r in out))


if __name__ == "__main__":
    main()