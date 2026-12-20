"""T105 shared machinery: table instances, query algebra, deletion, certificates.

The controlled unit is a numeric column of a PubTables-v2 table. A query instantiates
one operation family on that column with fixed row identities, so the same question can
be executed under different evidence-deletion masks.

Everything here is deterministic given the instance id and a seed; no model is used.
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

CORPUS_GLOB = (
    "/DataDisk2/yzx/doct/artifacts/T079/corpus/pubtablesv2/Full Documents/*/tables/*.json"
)
OPS = (
    "lookup",
    "diff",
    "ratio",
    "compare",
    "max",
    "argmax",
    "top2diff",
    "sum",
    "mean",
    "count",
    "filtered_count",
    "filtered_mean",
)

_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
_PAREN_RE = re.compile(r"\((.*)\)")


def parse_number(cell) -> float | None:
    """Parse a table cell as a number, rejecting ranges, CIs and footnote text."""
    if cell is None:
        return None
    text = str(cell).strip()
    if not text:
        return None
    text = text.replace("\u2212", "-").replace("\u2013", "-").replace("\u2014", "-")
    text = text.replace("\u00b7", ".").replace("\u00a0", " ")
    text = text.replace(",", "").replace("$", "").replace("\u20ac", "").replace("\u00a3", "")
    text = text.replace("%", "").strip()
    text = re.sub(r"\s+", " ", text)
    if text in {"", "-", "--", "NA", "N/A", "n/a", "nan", "NaN"}:
        return None
    negative = False
    match = _PAREN_RE.fullmatch(text)
    if match:
        negative = True
        text = match.group(1).strip()
    # Strip a single trailing footnote marker such as 12a or 3*.
    text = re.sub(r"(?<=\d)[a-zA-Z*#\u2020\u2021]+$", "", text)
    if not re.fullmatch(r"[-+]?\d+(?:\.\d+)?", text):
        return None
    value = float(text)
    return -value if negative else value


def stable_seed(*parts) -> int:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(digest[:16], 16)


@dataclass
class Instance:
    doc_id: str
    table_idx: int
    column_idx: int
    header: str
    values: dict[int, float]          # row id -> value
    labels: dict[int, str]            # row id -> row label (best effort)
    n_table_rows: int
    n_table_cols: int
    page_parts: list[dict] = field(default_factory=list)
    table_html: str = ""

    @property
    def iid(self) -> str:
        return f"{self.doc_id}:t{self.table_idx}:c{self.column_idx}"

    @property
    def rows(self) -> list[int]:
        return sorted(self.values)

    def to_json(self) -> dict:
        return {
            "iid": self.iid,
            "doc_id": self.doc_id,
            "table_idx": self.table_idx,
            "column_idx": self.column_idx,
            "header": self.header,
            "values": {str(k): v for k, v in self.values.items()},
            "labels": {str(k): v for k, v in self.labels.items()},
            "n_table_rows": self.n_table_rows,
            "n_table_cols": self.n_table_cols,
            "page_parts": self.page_parts,
        }


def iter_table_files(path_glob: str = CORPUS_GLOB) -> Iterable[str]:
    yield from sorted(glob.glob(path_glob))


def load_file_manifest(path_glob: str = CORPUS_GLOB) -> list[dict]:
    manifest = []
    for path in iter_table_files(path_glob):
        with open(path, "rb") as stream:
            digest = hashlib.sha256(stream.read()).hexdigest()
        manifest.append({"path": path, "sha256": digest, "bytes": os.path.getsize(path)})
    return manifest


def doc_id_from_path(path: str) -> str:
    return os.path.basename(path).split("_tables")[0]


def iter_instances(path_glob: str = CORPUS_GLOB, min_values: int = 8):
    """Yield numeric column instances. One table file can contain many tables."""
    for path in iter_table_files(path_glob):
        try:
            tables = json.load(open(path, encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(tables, list):
            continue
        doc_id = doc_id_from_path(path)
        for table_idx, table in enumerate(tables):
            grid = table.get("grid_con") or []
            if len(grid) < 3:
                continue
            n_rows = len(grid)
            n_cols = max((len(row) for row in grid), default=0)
            if n_cols < 2:
                continue
            header_row = grid[0]
            body = grid[1:]
            for column_idx in range(n_cols):
                values: dict[int, float] = {}
                labels: dict[int, str] = {}
                for row_idx, row in enumerate(body, start=1):
                    if column_idx >= len(row):
                        continue
                    value = parse_number(row[column_idx])
                    if value is None:
                        continue
                    values[row_idx] = value
                    label = ""
                    for cell_idx, cell in enumerate(row):
                        if cell_idx == column_idx:
                            continue
                        text = str(cell).strip() if cell is not None else ""
                        if text and parse_number(text) is None:
                            label = text
                            break
                    labels[row_idx] = label
                if len(values) < min_values:
                    continue
                header = str(header_row[column_idx]).strip() if column_idx < len(header_row) else ""
                yield Instance(
                    doc_id=doc_id,
                    table_idx=table_idx,
                    column_idx=column_idx,
                    header=header,
                    values=values,
                    labels=labels,
                    n_table_rows=n_rows,
                    n_table_cols=n_cols,
                    page_parts=table.get("parts") or [],
                    table_html=table.get("html") or "",
                )


# ---------------------------------------------------------------------------
# Query algebra
# ---------------------------------------------------------------------------

@dataclass
class Query:
    op: str
    support: tuple[int, ...] = ()
    threshold: float | None = None
    gold: object = None


def instantiate(inst: Instance, op: str, seed: int = 0) -> Query:
    """Instantiate one operation with fixed row identities (deterministic)."""
    rng = random.Random(stable_seed(inst.iid, op, seed))
    rows = inst.rows
    values = inst.values
    if op == "lookup":
        support = (rng.choice(rows),)
    elif op in {"diff", "ratio", "compare"}:
        if op == "ratio":
            candidates = [r for r in rows if values[r] != 0]
            if len(candidates) < 2:
                raise ValueError("ratio needs two nonzero values")
            a, b = rng.sample(candidates, 2)
        else:
            a, b = rng.sample(rows, 2)
        support = (a, b)
    elif op in {"filtered_count", "filtered_mean"}:
        ordered = sorted(values.values())
        threshold = ordered[len(ordered) // 2]
        support = ()
    else:
        threshold = None
        support = ()
    query = Query(op=op, support=tuple(support), threshold=locals().get("threshold"))
    query.gold = execute(query, inst.values)[0]
    return query


def execute(query: Query, observed: dict[int, float]):
    """Execute a query on observed values. Returns (answer, status)."""
    op = query.op
    if op == "lookup":
        row = query.support[0]
        return (observed[row], "ok") if row in observed else (None, "unknown")
    if op in {"diff", "ratio", "compare"}:
        a, b = query.support
        if a not in observed or b not in observed:
            return None, "unknown"
        if op == "diff":
            return observed[a] - observed[b], "ok"
        if op == "ratio":
            return (observed[a] / observed[b], "ok") if observed[b] != 0 else (None, "undefined")
        if observed[a] == observed[b]:
            return "tie", "ok"
        return (a if observed[a] > observed[b] else b), "ok"
    vals = list(observed.values())
    if op == "max":
        return (max(vals), "ok") if vals else (None, "unknown")
    if op == "argmax":
        if not vals:
            return None, "unknown"
        best = max(vals)
        winners = sorted(row for row, value in observed.items() if value == best)
        return (winners[0] if len(winners) == 1 else tuple(winners)), "ok"
    if op == "top2diff":
        if len(vals) < 2:
            return None, "unknown"
        ordered = sorted(vals, reverse=True)
        return ordered[0] - ordered[1], "ok"
    if op == "sum":
        return (sum(vals), "ok") if vals else (None, "unknown")
    if op == "mean":
        return (sum(vals) / len(vals), "ok") if vals else (None, "unknown")
    if op == "count":
        return len(vals), "ok"
    if op in {"filtered_count", "filtered_mean"}:
        selected = [v for v in vals if (v > query.threshold)]
        if op == "filtered_count":
            return len(selected), "ok"
        return (sum(selected) / len(selected), "ok") if selected else (None, "undefined")
    raise ValueError(op)


def same_answer(left, right, tol: float = 1e-9) -> bool:
    if left is None or right is None:
        return left is right
    if isinstance(left, tuple) or isinstance(right, tuple):
        return left == right
    if isinstance(left, str) or isinstance(right, str):
        return left == right
    return abs(float(left) - float(right)) <= tol * max(1.0, abs(float(right)))


def single_deletion_influence(inst: Instance, query: Query) -> dict:
    """Fraction of cells whose individual deletion changes/unknowns the answer.

    This is the empirical influence cardinality k/n that predicts the small-r
    deletion curve 1-(1-r)^k.
    """
    full = inst.values
    critical = 0
    for row in full:
        reduced = {r: v for r, v in full.items() if r != row}
        answer, status = execute(query, reduced)
        if status != "ok" or not same_answer(answer, query.gold):
            critical += 1
    return {"critical": critical, "n": len(full), "fraction": critical / len(full)}


def delete_mask(inst: Instance, rate: float, rng: random.Random) -> dict[int, float]:
    return {row: value for row, value in inst.values.items() if rng.random() >= rate}


def analytic_change_probability(k: int, rate: float) -> float:
    return 1.0 - (1.0 - rate) ** k