"""T107 P1: derive gold typed programs from PubTables-QA annotations and verify them.

For each clean question, build a candidate program from the annotated evidence cells
(operand/match/answer/lookup) and the case type, execute it with program_exec.execute_any,
and keep it only if the executed value matches the gold answer. Reports the executor
ceiling (fraction of questions whose gold-derived program reproduces the answer) and writes
supervised examples for a learned program inducer.

Run: python -m src.t107.program_data
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")

from src.t105.common import parse_number  # noqa: E402
from src.t107.program_exec import execute_any, tables_for  # noqa: E402
from src.t107.e1_rescore import revised_gold  # noqa: E402

T107 = Path("research/results/T107")
ANN = "/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/metadata/annotations.jsonl"


def close(a, b):
    if a is None or b is None:
        return False
    try:
        a, b = float(a), float(b)
    except Exception:
        return False
    return abs(a - b) <= max(0.5001 * 10 ** -2, 1e-4 * abs(b)) * 1.01


def derive_program(row):
    """Return a candidate program derived from the annotation, or None."""
    qid = row["qid"]
    ann = ANN_MAP.get(qid)
    if not ann:
        return None
    cells = ann.get("cell_values") or []
    gold = parse_number(row["answer"])
    case = row["case_name"]
    # operands: prefer operand, then answer/lookup/match
    def pick(roles):
        out = []
        for c in cells:
            if c.get("role") in roles:
                ti, ri, ci = c.get("table_id"), c.get("row_idx"), c.get("col_idx")
                if isinstance(ti, int) and ri is not None and ci is not None:
                    v = parse_number(c.get("value"))
                    if v is not None:
                        out.append((ti, ri, ci, v))
        return out
    operands = pick({"operand"})
    matches = pick({"match"})
    answers = pick({"answer", "lookup"})

    def single_column_prog(prog_ops):
        if len(prog_ops) < 2:
            return None
        cols = {(t, c) for t, _, c, _ in prog_ops}
        tabs = {t for t, _, _, _ in prog_ops}
        if len(cols) != 1 or len(tabs) != 1:
            return None
        t, c = next(iter(cols))
        return t, c, [r for _, r, _, _ in prog_ops]

    if case in ("multi_page_difference", "document_level_difference"):
        if len(operands) == 2:
            sp = single_column_prog(operands)
            if sp:
                t, c, rows = sp
                return {"op": "diff", "table": t, "column": f"c{c}",
                        "row_a": f"r{rows[0]}", "row_b": f"r{rows[1]}"}
    if case == "multi_page_ratio":
        if len(operands) == 2:
            sp = single_column_prog(operands)
            if sp:
                t, c, rows = sp
                return {"op": "ratio", "table": t, "column": f"c{c}",
                        "row_a": f"r{rows[0]}", "row_b": f"r{rows[1]}"}
    if case in ("multi_page_aggregation", "document_level_aggregation"):
        source = operands
        sp = single_column_prog(source)
        if sp and len(source) <= 15:
            t, c, rows = sp
            vals = [v for _, _, _, v in source]
            if gold is not None and close(sum(vals), gold):
                return {"op": "sum", "table": t, "column": f"c{c}",
                        "rows": [f"r{r}" for r in rows]}
            if gold is not None and close(len(vals), gold):
                return {"op": "count", "table": t, "column": f"c{c}",
                        "rows": [f"r{r}" for r in rows]}
    if case == "multi_page_filtered_aggregation":
        source = matches if matches else operands
        sp = single_column_prog(source)
        if sp and len(source) <= 15:
            t, c, rows = sp
            vals = [v for _, _, _, v in source]
            if gold is not None and close(sum(vals), gold):
                return {"op": "sum", "table": t, "column": f"c{c}",
                        "rows": [f"r{r}" for r in rows]}
            if gold is not None and close(len(vals), gold):
                return {"op": "count", "table": t, "column": f"c{c}",
                        "rows": [f"r{r}" for r in rows]}
    if case in ("multi_page_condition_then_lookup", "multi_page_rank_comparison",
                "single_table_multi_hop"):
        if len(answers) == 1:
            t, r, c, v = answers[0]
            if gold is not None and close(v, gold):
                return {"op": "lookup", "table": t, "column": f"c{c}", "row": f"r{r}"}
    return None


ANN_MAP = {}


def main():
    for line in open(ANN):
        row = json.loads(line)
        ANN_MAP[row["qid"]] = row["annotation"]
    rows = [json.loads(line) for line in open(T107 / "s1_binding_rows.jsonl")]
    rows = [r for r in rows if r.get("clean")]
    split = json.load(open(T107 / "split.json"))
    dev, held = set(split["dev_docs"]), set(split["heldout_docs"])
    out, stats = [], collections.Counter()
    by_case = collections.defaultdict(collections.Counter)
    for row in rows:
        by_case[row["case_name"]]["n"] += 1
        prog = derive_program(row)
        if prog is None:
            by_case[row["case_name"]]["no_program"] += 1
            continue
        result = execute_any(prog, tables_for(row["doc"]), row["question"])
        val = result.get("value")
        gold = parse_number(row["answer"])
        ok = close(val, gold) if (val is not None and gold is not None) else False
        stats["derived"] += 1
        stats["exec_ok"] += int(result.get("status") == "ok")
        stats["verified"] += int(ok)
        by_case[row["case_name"]]["derived"] += 1
        by_case[row["case_name"]]["verified"] += int(ok)
        if ok:
            out.append({
                "qid": row["qid"], "doc": row["doc"], "case_name": row["case_name"],
                "question": row["question"], "gold_answer": row["answer"],
                "program": prog, "value": val,
                "split": "dev" if row["doc"] in dev else ("held" if row["doc"] in held else "other"),
            })
    with (T107 / "program_data.jsonl").open("w") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "n_clean": len(rows),
        "derived": stats["derived"],
        "exec_ok": stats["exec_ok"],
        "verified": stats["verified"],
        "verified_by_split": dict(collections.Counter(r["split"] for r in out)),
        "by_case": {k: dict(v) for k, v in by_case.items()},
    }
    (T107 / "program_data_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "by_case"}, indent=1))
    for k, v in sorted(by_case.items(), key=lambda kv: -kv[1]["n"]):
        print(f"  {dict(v)}  {k}")


if __name__ == "__main__":
    main()