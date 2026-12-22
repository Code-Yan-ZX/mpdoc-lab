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


def _execute_impl(program, tables):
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
        "argmax_row", "argmin_row", "top2_ratio", "top2_diff", "header_of",
        "row_of_value", "compare", "chain_join", "diff_row", "ratio_row",
    }:
        return {"value": None, "evidence": [], "status": f"unsupported_op:{op}"}

    def cell(r, c):
        ok = 0 <= r < len(grid) and 0 <= c < len(grid[r])
        v = parse_cell_number(grid[r][c]) if ok else None
        return {"t": ti, "r": r, "c": c, "value": v,
                "raw": str(grid[r][c]) if ok else ""}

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



    if op in ("diff_row", "ratio_row"):
        r, _ = resolve_row(meta, program.get("row"))
        if r is None:
            return {"value": None, "evidence": [], "status": "row_unresolved"}
        ca, _ = resolve_column(meta, program.get("column_a"))
        cb, _ = resolve_column(meta, program.get("column_b"))
        if ca is None or cb is None:
            return {"value": None, "evidence": [], "status": "column_unresolved"}
        a = parse_cell_number(grid[r][ca]) if ca < len(grid[r]) else None
        b = parse_cell_number(grid[r][cb]) if cb < len(grid[r]) else None
        if a is None or b is None:
            return {"value": None, "evidence": [cell(r, ca), cell(r, cb)],
                    "status": "non_numeric"}
        if op == "diff_row":
            value = a - b
        else:
            value = a / b if b != 0 else None
        return {"value": value, "evidence": [cell(r, ca), cell(r, cb)], "status": "ok"}

    if op in ("top2_ratio", "top2_diff"):
        c, _ = resolve_column(meta, program.get("column"))
        if c is None:
            return {"value": None, "evidence": [], "status": "column_unresolved"}
        labels = program.get("rows")
        if labels:
            rows, missing = resolve_rows_by_labels(meta, labels)
            if missing:
                return {"value": None, "evidence": [], "status": "rows_unresolved"}
        else:
            rows, _, err = filter_rows(meta, program.get("filters") or program.get("filter"))
            if err:
                return {"value": None, "evidence": [], "status": err}
        vals = []
        for r in rows:
            v = parse_cell_number(grid[r][c]) if c < len(grid[r]) else None
            if v is not None:
                vals.append((v, r))
        vals.sort(key=lambda x: -x[0])
        if len(vals) < 2:
            return {"value": None, "evidence": [], "status": "fewer_than_two_values"}
        (v1, r1), (v2, r2) = vals[0], vals[1]
        if op == "top2_diff":
            value = v1 - v2
        else:
            value = v1 / v2 if v2 != 0 else None
        return {"value": value, "evidence": [cell(r1, c), cell(r2, c)], "status": "ok"}

    if op == "header_of":
        val = program.get("value")
        try:
            val = float(val)
        except Exception:
            return {"value": None, "evidence": [], "status": "bad_value"}
        label = program.get("row")
        if label is not None:
            r, _ = resolve_row(meta, label)
            rows = [r] if r is not None else []
        else:
            rows = list(range(first_data, len(grid)))
        hits = []
        for r in rows:
            for c in range(len(grid[r])):
                v = parse_cell_number(grid[r][c])
                if v is not None and abs(v - val) <= max(1e-6, 1e-4 * abs(val)):
                    hits.append((r, c, paths[c] if c < len(paths) else str(grid[0][c])))
        if not hits:
            return {"value": None, "evidence": [], "status": "value_not_found"}
        headers = list(dict.fromkeys(h[2] for h in hits if h[2]))
        r0, c0, h0 = hits[0]
        return {"value": headers[0] if headers else h0,
                "evidence": [cell(r0, c0)], "status": "ok"}

    if op == "row_of_value":
        c, _ = resolve_column(meta, program.get("column"))
        if c is None:
            return {"value": None, "evidence": [], "status": "column_unresolved"}
        val = program.get("value")
        try:
            val = float(val)
        except Exception:
            return {"value": None, "evidence": [], "status": "bad_value"}
        lc, _ = resolve_column(meta, program.get("label_column", "c0"))
        lc = lc if lc is not None else 0
        for r in range(first_data, len(grid)):
            v = parse_cell_number(grid[r][c]) if c < len(grid[r]) else None
            if v is not None and abs(v - val) <= max(1e-6, 1e-4 * abs(val)):
                label = str(grid[r][lc]) if lc < len(grid[r]) else str(grid[r][0])
                return {"value": label, "evidence": [cell(r, c)], "status": "ok"}
        return {"value": None, "evidence": [], "status": "value_not_found"}

    if op == "compare":
        c, _ = resolve_column(meta, program.get("column"))
        if c is None:
            return {"value": None, "evidence": [], "status": "column_unresolved"}
        ra, _ = resolve_row(meta, program.get("row_a"))
        rb, _ = resolve_row(meta, program.get("row_b"))
        if ra is None or rb is None:
            return {"value": None, "evidence": [], "status": "row_unresolved"}
        va = parse_cell_number(grid[ra][c]) if c < len(grid[ra]) else None
        vb = parse_cell_number(grid[rb][c]) if c < len(grid[rb]) else None
        if va is None or vb is None:
            return {"value": None, "evidence": [cell(ra, c), cell(rb, c)],
                    "status": "non_numeric"}
        want = str(program.get("which", "higher")).lower()
        pick = ra if ((want in ("higher", "larger", "more")) == (va >= vb)) else rb
        lc, _ = resolve_column(meta, program.get("label_column", "c0"))
        lc = lc if lc is not None else 0
        label = str(grid[pick][lc]) if lc < len(grid[pick]) else str(grid[pick][0])
        return {"value": label,
                "evidence": [cell(ra, c), cell(rb, c)], "status": "ok"}

    if op == "chain_join":
        try:
            ta = int(program.get("table_a"))
            tb = int(program.get("table_b"))
        except Exception:
            return {"value": None, "evidence": [], "status": "bad_table"}
        if not (1 <= ta <= len(tables) and 1 <= tb <= len(tables)):
            return {"value": None, "evidence": [], "status": "table_oob"}
        meta_a = table_meta(tables[ta - 1])
        meta_b = table_meta(tables[tb - 1])
        ca, _ = resolve_column(meta_a, program.get("column_a"))
        if ca is None:
            return {"value": None, "evidence": [], "status": "column_unresolved"}
        rows_a, _, err = filter_rows(meta_a, program.get("filters") or program.get("filter"))
        if err:
            return {"value": None, "evidence": [], "status": err}
        best = None
        for r in rows_a:
            v = parse_cell_number(meta_a[0][r][ca]) if ca < len(meta_a[0][r]) else None
            if v is None:
                continue
            if best is None or (v > best[0] if str(program.get("agg_a", "argmin")) == "argmax" else v < best[0]):
                best = (v, r)
        if best is None:
            return {"value": None, "evidence": [], "status": "no_numeric_values"}
        _, ra_best = best
        eca, _ = resolve_column(meta_a, program.get("entity_column_a", "c0"))
        eca = eca if eca is not None else 0
        entity = norm(meta_a[0][ra_best][eca]) if eca < len(meta_a[0][ra_best]) else ""
        ecb, _ = resolve_column(meta_b, program.get("entity_column_b", "c0"))
        ecb = ecb if ecb is not None else 0
        cb, _ = resolve_column(meta_b, program.get("column_b"))
        if cb is None:
            return {"value": None, "evidence": [], "status": "column_unresolved"}
        match_row, best_score = None, 0.0
        for r in range(meta_b[3], len(meta_b[0])):
            cand = norm(meta_b[0][r][ecb]) if ecb < len(meta_b[0][r]) else ""
            if not cand:
                continue
            if cand == entity:
                best_score, match_row = 3.0, r
                break
            et, ct = tokset(entity), tokset(cand)
            score = len(et & ct) / max(1, len(et)) if et and ct else 0.0
            if score > best_score:
                best_score, match_row = score, r
        if match_row is None or best_score < 0.6:
            return {"value": None, "evidence": [cell(ra_best, ca)],
                    "status": "join_entity_unresolved"}
        value = parse_cell_number(meta_b[0][match_row][cb]) if cb < len(meta_b[0][match_row]) else None
        if value is None:
            value = str(meta_b[0][match_row][cb]) if cb < len(meta_b[0][match_row]) else ""
        return {"value": value,
                "evidence": [cell(ra_best, ca),
                             {"t": tb, "r": match_row, "c": cb,
                              "value": value, "raw": str(meta_b[0][match_row][cb])}],
                "status": "ok"}

    return {"value": None, "evidence": [], "status": "unreachable"}


def execute(program, tables):
    """Exception-safe wrapper around the deterministic executor."""
    try:
        return _execute_impl(program, tables)
    except Exception as exc:  # ragged tables / malformed programs must not crash a run
        return {"value": None, "evidence": [],
                "status": f"exec_exception:{type(exc).__name__}"}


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
        ok_results = [r for r in results
                      if r["status"] in ("ok", "ok_text") and r["value"] is not None]
        if not ok_results:
            return results[-1] if results else {"value": None, "evidence": [],
                                                "status": "empty_program_list"}
        q = question.lower()
        vals = [r["value"] for r in ok_results]
        ev = [c for r in ok_results for c in r["evidence"]]
        numeric = all(isinstance(v, (int, float)) for v in vals)
        # comparison question ("which ... higher/lower"), e.g. odds ratio compare
        if (numeric and len(ok_results) >= 2 and "which" in q
                and any(w in q for w in ("higher", "lower", "greater", "smaller",
                                         "largest", "smallest"))):
            labels = []
            for r in ok_results:
                e = r["evidence"][0]
                grid = tables[e["t"] - 1]["grid_con"]
                labels.append(str(grid[e["r"]][0]))
            lower = any(w in q for w in ("lower", "lowest", "smaller", "less", "least"))
            pick = labels[0] if ((vals[0] >= vals[1]) != lower) else labels[1]
            return {"value": pick, "evidence": ev, "status": "ok_compare"}
        strong_agg = any(w in q for w in (
            "average", "mean of", "total of", "sum of", "difference", "combined",
            "how many more", "exceed"))
        asks_multi = (len(ok_results) >= 2 and (" and " in q or "," in q)
                      and not strong_agg)
        if asks_multi:
            if numeric:
                return {"value": ", ".join(f"{v:g}" for v in vals), "evidence": ev,
                        "status": "ok_multi_numeric"}
            if all(isinstance(v, str) for v in vals):
                return {"value": ", ".join(dict.fromkeys(vals)), "evidence": ev,
                        "status": "ok_multi"}
        if numeric:
            if any(w in q for w in ("average", "mean of")):
                return {"value": sum(vals) / len(vals), "evidence": ev,
                        "status": "ok_list_mean"}
            if any(w in q for w in ("total", "sum", "combined", "add ", "added")):
                return {"value": sum(vals), "evidence": ev, "status": "ok_list_sum"}
            if "ratio" in q and len(vals) >= 2:
                if any(w in q for w in ("largest", "second-largest", "larger to", "second largest")):
                    hi, lo = max(vals[:2]), min(vals[:2])
                    return {"value": hi / lo if lo else None, "evidence": ev,
                            "status": "ok_list_ratio"}
                return {"value": vals[0] / vals[1] if vals[1] else None,
                        "evidence": ev, "status": "ok_list_ratio"}
            if any(w in q for w in ("difference", "how many more", "how much", "exceed",
                                    "higher", "lower", "compare")):
                if len(vals) >= 2:
                    if any(w in q for w in ("lower", "less", "fewer")):
                        return {"value": vals[1] - vals[0], "evidence": ev,
                                "status": "ok_list_diff"}
                    return {"value": vals[0] - vals[1], "evidence": ev,
                            "status": "ok_list_diff"}
        if len(ok_results) >= 2 and all(isinstance(v, str) for v in vals):
            if any(w in q for w in (" and ", "which", "list", "give")):
                return {"value": ", ".join(dict.fromkeys(vals)), "evidence": ev,
                        "status": "ok_multi"}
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