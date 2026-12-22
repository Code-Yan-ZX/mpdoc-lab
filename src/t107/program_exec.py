"""Deterministic executor for typed table programs over PubTables-v2 gold grids.

A program names an operation, a table, column header path(s), row label(s) and/or value
filters. The executor resolves labels to grid coordinates, applies filters to numeric
cells, computes the result, and returns the exact evidence cells used. Binding is exact by
construction once the program is induced; the open problem is program induction.

Supported ops:
  lookup            column + row -> cell value
  diff, ratio       column + row_a, row_b -> a-b / a/b
  sum, mean, max, min, count   column + rows (or filter) -> aggregate
  filter_count, filter_sum, filter_mean   filters + column
  argmax_value, argmin_value  column (search) + return_column + optional filters
  argmax_row, argmin_row      column + optional filters -> row label

Run a smoke test: python -m src.t107.program_exec
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, ".")

from src.t105.common import parse_number  # noqa: E402
from src.t107.s1_binding_benchmark import (  # noqa: E402
    header_rows, column_paths, norm, toks,
)

CORPUS = "/DataDisk2/yzx/doct/artifacts/T079/corpus/pubtablesv2/Full Documents"
STOP = set(
    "the a an of in on for to and or is are was were what which how many much total all "
    "value values table column row rows across both pages page according under between than "
    "that this these those with without by from at as be been it its their there also only "
    "other others any each more most less least highest lowest larger smaller largest "
    "smallest combined sum add difference ratio percent percentage".split()
)


def tokset(s):
    return set(toks(s))


def parse_cell_number(value):
    """Unit-tolerant cell number parser.

    Strict parse_number first (ranges/CIs rejected there). Then accept a cell whose
    numeric content is a leading number followed by unit words (e.g. '115 cadavers',
    '5.3 ml'), a percentage, or a point estimate followed by a confidence interval
    ('61.5 (54.5, 66.8)' -> 61.5). Reject pure counts of words with no leading number.
    """
    strict = parse_number(value)
    if strict is not None:
        return strict
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    text = text.replace("\u2212", "-").replace("\u2013", "-").replace("\u2014", "-")
    text = text.replace(",", "").replace("$", "").replace("\u20ac", "").replace("\u00a3", "")
    # leading number with unit text
    m = re.match(r"^\(?\s*(-?\d+(?:\.\d+)?)\s*\)?\s*%?(?:\s+[A-Za-z].*)?$", text)
    if m:
        val = float(m.group(1))
        if text.strip().startswith("(") and ")" in text:
            val = -val
        return val
    # point estimate followed by parenthetical CI
    m = re.match(r"^\s*(-?\d+(?:\.\d+)?)\s*\([^)]*\)\s*%?$", text)
    if m:
        return float(m.group(1))
    return None


def tables_for(doc):
    for split in ("test", "val"):
        path = f"{CORPUS}/{split}/tables/{doc}_tables.json"
        if os.path.exists(path):
            return json.load(open(path))
    return []


def table_meta(table):
    grid = table.get("grid_con") or []
    hrows = header_rows(grid)
    ncols = max((len(row) for row in grid), default=0)
    paths = column_paths(grid, hrows, ncols)
    first_data = max(hrows) + 1
    return grid, hrows, paths, first_data


def resolve_column(meta, name):
    grid, hrows, paths, first_data = meta
    if name is None:
        return None, 0.0
    if isinstance(name, (int, float)):
        c = int(name)
        return (c, 3.0) if 0 <= c < len(paths) else (None, 0.0)
    m = re.fullmatch(r"(?:c|col|column)\s*[\s:=_-]?\s*(\d+)", str(name).strip().lower())
    if m:
        c = int(m.group(1))
        return (c, 3.0) if 0 <= c < len(paths) else (None, 0.0)
    name_n = norm(name)
    best = (0.0, None)
    for c, path in enumerate(paths):
        p = norm(path)
        if not p:
            continue
        if p == name_n:
            score = 3.0
        elif name_n and (name_n in p or p in name_n):
            score = 2.0
        else:
            nt, pt = tokset(name), tokset(path)
            if not nt or not pt:
                continue
            score = len(nt & pt) / max(1, len(nt))
        if score > best[0]:
            best = (score, c)
    return (best[1], best[0]) if best[0] >= 0.5 else (None, best[0])


def row_text(grid, r):
    return " ".join(str(x) for x in grid[r] if parse_number(x) is None)


def resolve_row(meta, label):
    grid, hrows, paths, first_data = meta
    if label is None:
        return None, 0.0
    if isinstance(label, int):
        if 0 <= label < len(grid):
            return label, 3.0
        return None, 0.0
    m = re.fullmatch(r"(?:r|row)\s*[\s:=_-]?\s*(\d+)", str(label).strip().lower())
    if m:
        r = int(m.group(1))
        return (r, 3.0) if 0 <= r < len(grid) else (None, 0.0)
    lab = norm(label)
    best = (0.0, None)
    for r in range(first_data, len(grid)):
        rt = norm(row_text(grid, r))
        if not rt:
            continue
        if rt == lab:
            score = 3.0
        elif lab in rt or rt in lab:
            score = 2.0
        else:
            lt, rt_t = tokset(label), tokset(rt)
            if not lt or not rt_t:
                continue
            score = len(lt & rt_t) / max(1, len(lt))
        if score > best[0]:
            best = (score, r)
    return (best[1], best[0]) if best[0] >= 0.6 else (None, best[0])


def _cmp(value, op, target):
    op = str(op).strip().lower()
    if op in ("contains", "substring", "has"):
        return str(target).lower() in str(value).lower()
    if op in ("startswith", "starts_with"):
        return str(value).lower().startswith(str(target).lower())
    if isinstance(value, str) or isinstance(target, str):
        a, b = str(value).strip().lower(), str(target).strip().lower()
        if op in ("==", "=", "eq", "equal"):
            return a == b
        if op in ("!=", "ne", "not_equal"):
            return a != b
        return False
    try:
        value, target = float(value), float(target)
    except Exception:
        return False
    if op in (">=", "ge", "greater_equal", "at_least", "gte"):
        return value >= target
    if op in (">", "gt", "greater", "greater_than"):
        return value > target
    if op in ("<=", "le", "less_equal", "at_most", "lte"):
        return value <= target
    if op in ("<", "lt", "less", "less_than"):
        return value < target
    if op in ("==", "=", "eq", "equal"):
        return abs(value - target) <= 1e-9
    if op in ("!=", "ne", "not_equal"):
        return abs(value - target) > 1e-9
    return False


def filter_rows(meta, filters):
    grid, hrows, paths, first_data = meta
    if not filters:
        return list(range(first_data, len(grid))), [], None
    if isinstance(filters, dict):
        filters = [filters]
    resolved = []
    for f in filters:
        c, score = resolve_column(meta, f.get("column"))
        if c is None:
            return None, [], f"unresolved_filter_column:{f.get('column')}"
        op = str(f.get("op", "==")).strip().lower()
        target = f.get("value")
        # Dynamic aggregate threshold ("at least the column average").
        if isinstance(target, str) and target.strip().lower() in (
                "mean", "average", "avg", "max", "min", "median"):
            nums = [parse_cell_number(grid[r][c])
                    for r in range(first_data, len(grid)) if c < len(grid[r])]
            nums = [x for x in nums if x is not None]
            if not nums:
                return None, [], "empty_threshold_column"
            key = target.strip().lower()
            if key in ("mean", "average", "avg"):
                target = sum(nums) / len(nums)
            elif key == "max":
                target = max(nums)
            elif key == "min":
                target = min(nums)
            else:
                nums.sort()
                n = len(nums)
                target = nums[n // 2] if n % 2 else (nums[n // 2 - 1] + nums[n // 2]) / 2
        numeric = not isinstance(target, str)
        if numeric:
            try:
                target = float(target)
            except Exception:
                numeric = False
        resolved.append((c, op, target, numeric))
    rows = []
    for r in range(first_data, len(grid)):
        ok = True
        for c, op, target, numeric in resolved:
            raw = grid[r][c] if c < len(grid[r]) else ""
            if numeric:
                v = parse_cell_number(raw)
                if v is None or not _cmp(v, op, target):
                    ok = False
                    break
            else:
                if not _cmp(raw, op, target):
                    ok = False
                    break
        if ok:
            rows.append(r)
    return rows, resolved, None


def resolve_rows_by_labels(meta, labels):
    rows = []
    missing = []
    for lab in labels:
        r, score = resolve_row(meta, lab)
        if r is None:
            missing.append(lab)
        else:
            rows.append(r)
    return rows, missing


def execute(program, tables):
    """Return dict(value, evidence, status)."""
    raw_t = program.get("table", 1)
    try:
        if isinstance(raw_t, str):
            m = re.search(r"\d+", raw_t)
            ti = int(m.group(0)) if m else 1
        else:
            ti = int(raw_t)
    except Exception:
        return {"value": None, "evidence": [], "status": "bad_table"}
    if not (1 <= ti <= len(tables)):
        return {"value": None, "evidence": [], "status": "table_oob"}
    table = tables[ti - 1]
    meta = table_meta(table)
    grid, hrows, paths, first_data = meta
    op = str(program.get("op", "")).lower()
    if op not in {
        "lookup", "diff", "ratio", "sum", "mean", "max", "min", "count",
        "filter_count", "filter_sum", "filter_mean", "argmax_value", "argmin_value",
        "argmax_row", "argmin_row",
    }:
        return {"value": None, "evidence": [], "status": f"unsupported_op:{op}"}

    def cell(r, c):
        v = parse_cell_number(grid[r][c]) if c < len(grid[r]) else None
        return {"t": ti, "r": r, "c": c, "value": v,
                "raw": str(grid[r][c]) if c < len(grid[r]) else ""}

    if op in ("diff", "ratio", "lookup"):
        c, _ = resolve_column(meta, program.get("column"))
        if c is None:
            return {"value": None, "evidence": [], "status": "column_unresolved"}
        if op == "lookup":
            r, _ = resolve_row(meta, program.get("row", program.get("row_a")))
            if r is None:
                return {"value": None, "evidence": [], "status": "row_unresolved"}
            a = parse_cell_number(grid[r][c]) if c < len(grid[r]) else None
            if a is None:
                raw = str(grid[r][c]) if c < len(grid[r]) else ""
                if raw.strip():
                    return {"value": raw.strip(), "evidence": [cell(r, c)], "status": "ok_text"}
                return {"value": None, "evidence": [cell(r, c)], "status": "non_numeric"}
            return {"value": a, "evidence": [cell(r, c)], "status": "ok"}
        ra, _ = resolve_row(meta, program.get("row_a"))
        rb, _ = resolve_row(meta, program.get("row_b"))
        if ra is None or rb is None:
            return {"value": None, "evidence": [], "status": "row_unresolved"}
        a = parse_cell_number(grid[ra][c]) if c < len(grid[ra]) else None
        b = parse_cell_number(grid[rb][c]) if c < len(grid[rb]) else None
        if a is None or b is None:
            return {"value": None, "evidence": [cell(ra, c), cell(rb, c)], "status": "non_numeric"}
        if op == "diff":
            value = a - b
        else:
            value = a / b if b != 0 else None
        return {"value": value, "evidence": [cell(ra, c), cell(rb, c)], "status": "ok"}

    if op in ("sum", "mean", "max", "min", "count"):
        c, _ = resolve_column(meta, program.get("column"))
        if c is None:
            return {"value": None, "evidence": [], "status": "column_unresolved"}
        labels = program.get("rows")
        if labels:
            rows, missing = resolve_rows_by_labels(meta, labels)
            if missing:
                return {"value": None, "evidence": [], "status": f"rows_unresolved:{len(missing)}"}
        else:
            rows, _, err = filter_rows(meta, program.get("filters") or program.get("filter"))
            if err:
                return {"value": None, "evidence": [], "status": err}
        cells = [cell(r, c) for r in rows]
        vals = [x["value"] for x in cells if x["value"] is not None]
        if op == "count":
            return {"value": float(len(rows)), "evidence": cells, "status": "ok"}
        if not vals:
            return {"value": None, "evidence": cells, "status": "no_numeric_values"}
        if op == "sum":
            value = sum(vals)
        elif op == "mean":
            value = sum(vals) / len(vals)
        elif op == "max":
            value = max(vals)
        else:
            value = min(vals)
        return {"value": value, "evidence": cells, "status": "ok"}

    if op in ("filter_count", "filter_sum", "filter_mean"):
        rows, _, err = filter_rows(meta, program.get("filters") or program.get("filter"))
        if err:
            return {"value": None, "evidence": [], "status": err}
        c, _ = resolve_column(meta, program.get("column"))
        if c is None:
            return {"value": None, "evidence": [], "status": "column_unresolved"}
        cells = [cell(r, c) for r in rows]
        if op == "filter_count":
            return {"value": float(len(rows)), "evidence": cells, "status": "ok"}
        vals = [x["value"] for x in cells if x["value"] is not None]
        if not vals:
            return {"value": None, "evidence": cells, "status": "no_numeric_values"}
        value = sum(vals) if op == "filter_sum" else sum(vals) / len(vals)
        return {"value": value, "evidence": cells, "status": "ok"}

    if op in ("argmax_value", "argmin_value", "argmax_row", "argmin_row"):
        c, _ = resolve_column(meta, program.get("column"))
        if c is None:
            return {"value": None, "evidence": [], "status": "column_unresolved"}
        rows, _, err = filter_rows(meta, program.get("filters") or program.get("filter"))
        if err:
            return {"value": None, "evidence": [], "status": err}
        best = None
        for r in rows:
            v = parse_cell_number(grid[r][c]) if c < len(grid[r]) else None
            if v is None:
                continue
            if best is None or (v > best[0] if op.startswith("argmax") else v < best[0]):
                best = (v, r)
        if best is None:
            return {"value": None, "evidence": [], "status": "no_numeric_values"}
        _, r_best = best
        if op == "argmax_row" or op == "argmin_row":
            label = str(grid[r_best][0]) if grid[r_best] else ""
            return {"value": label, "evidence": [cell(r_best, c)],
                    "status": "ok", "row_label": label}
        rc, _ = resolve_column(meta, program.get("return_column"))
        if rc is None:
            return {"value": None, "evidence": [cell(r_best, c)],
                    "status": "return_column_unresolved"}
        value = parse_cell_number(grid[r_best][rc]) if rc < len(grid[r_best]) else None
        if value is None and rc < len(grid[r_best]) and str(grid[r_best][rc]).strip():
            return {"value": str(grid[r_best][rc]).strip(),
                    "evidence": [cell(r_best, c), cell(r_best, rc)], "status": "ok_text"}
        return {"value": value, "evidence": [cell(r_best, c), cell(r_best, rc)],
                "status": "ok"}

    return {"value": None, "evidence": [], "status": "unreachable"}


def execute_any(program, tables, question=""):
    """Execute a single program or a list of programs emitted by a model.

    If the model emits a list containing an explicit aggregate/diff/ratio/rank op, execute
    the last such op. If every element is a lookup, sum them when the question asks for a
    total, otherwise return the last lookup.
    """
    if program is None:
        return {"value": None, "evidence": [], "status": "no_program"}
    if isinstance(program, list):
        programs = [p for p in program if isinstance(p, dict)]
        if not programs:
            return {"value": None, "evidence": [], "status": "empty_program_list"}
        non_lookup = [p for p in programs
                      if str(p.get("op", "")).lower() not in ("lookup", "")]
        if non_lookup:
            return execute(non_lookup[-1], tables)
        results = [execute(p, tables) for p in programs]
        ok_results = [r for r in results if r["status"] == "ok" and r["value"] is not None]
        if not ok_results:
            return results[-1] if results else {"value": None, "evidence": [],
                                                "status": "empty_program_list"}
        q = question.lower()
        if any(w in q for w in ("total", "sum", "combined", "add ", "added")):
            vals = [r["value"] for r in ok_results]
            ev = [c for r in ok_results for c in r["evidence"]]
            return {"value": sum(vals), "evidence": ev, "status": "ok_list_sum"}
        if any(w in q for w in ("difference", "how many more", "higher", "lower", "compare")):
            if len(ok_results) >= 2:
                vals = [r["value"] for r in ok_results]
                ev = [c for r in ok_results for c in r["evidence"]]
                return {"value": vals[0] - vals[1], "evidence": ev, "status": "ok_list_diff"}
        return ok_results[-1]
    return execute(program, tables)


def smoke():
    """Hand-built programs on known questions."""
    doc = "PMC10512758"
    tables = tables_for(doc)
    tests = [
        {"op": "filter_sum", "table": 2, "column": "Normal Number",
         "filters": [{"column": "Variables", "op": "==", "value": "x"}]},
    ]
    # direct lookup: add Normal counts for Rural/Kamis/Tanoma/Secondary
    tables_ = tables
    meta = table_meta(tables_[1])
    print("columns", meta[2][:6])
    progs = [
        {"op": "lookup", "table": 2, "column": "Normal Number", "row": "Residence Rural"},
        {"op": "diff", "table": 1, "column": "Year", "row_a": "Daci A, et al.",
         "row_b": "Yamanturk P, et al."},
    ]
    for p in progs:
        print(p, "->", execute(p, tables_))


if __name__ == "__main__":
    smoke()