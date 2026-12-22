"""T107 S1: gold-binding benchmark + independent vs joint selection decomposition.

For every PubTables-QA v3 question whose numeric value-bearing annotation cells align
exactly to the PubTables-v2 `grid_con`:

  * build the untruncated numeric-cell universe of the question's gold tables;
  * rank cells with a BM25 cell retriever (row text + hierarchical column path + caption);
  * measure per-cell rank of every gold cell (candidate containment);
  * compare independent top-n set selection with a column-consistent joint selector and
    an oracle-column upper bound.

The n used in the diagnostic is the gold set size (size-oracle). A deployed method must
predict n from the operation; that is a Stage-1 problem. Gold is never an input.

Run: python -m src.t107.s1_binding_benchmark
"""
from __future__ import annotations

import collections
import json
import math
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, ".")

from src.t105.common import parse_number  # noqa: E402

CORPUS = "/DataDisk2/yzx/doct/artifacts/T079/corpus/pubtablesv2/Full Documents"
ANN = "/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/metadata/annotations.jsonl"
QA = "/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/data/test.jsonl"
OUT = Path("research/results/T107")
VALUE_ROLES = {"operand", "match", "answer", "lookup", "condition"}
STOP = set(
    "the a an of in on for to and or is are was were what which how many much total all "
    "value values table column row rows across both pages page according under between than "
    "that this these those with without by from at as be been it its their there also only "
    "other others any each more most less least highest lowest larger smaller largest "
    "smallest combined sum add difference ratio percent percentage".split()
)


def tables_for(doc):
    for split in ("test", "val"):
        path = f"{CORPUS}/{split}/tables/{doc}_tables.json"
        if os.path.exists(path):
            return json.load(open(path))
    return []


def norm(s):
    s = str(s).replace("\u2212", "-").replace("\u2013", "-").replace("\u2014", "-")
    s = s.replace(",", "").replace("$", "").replace("%", "")
    return re.sub(r"\s+", " ", s).strip().lower()


def toks(s):
    return [w for w in re.findall(r"[a-z0-9]+", str(s).lower())
            if len(w) > 1 and w not in STOP]


def header_rows(grid):
    k = 0
    for r in range(min(5, len(grid))):
        if any(parse_number(x) is not None for x in grid[r][1:]):
            break
        k = r + 1
    return list(range(max(1, k)))


def column_paths(grid, hrows, ncols):
    paths = []
    for c in range(ncols):
        path = []
        for r in hrows:
            value = grid[r][c] if c < len(grid[r]) else ""
            if value and (not path or path[-1] != str(value)):
                path.append(str(value))
        paths.append(" ".join(path))
    return paths


def cell_universe(tables):
    """Every non-empty cell in the data rows (text and numeric)."""
    cells = []
    for ti, table in enumerate(tables, 1):
        grid = table.get("grid_con") or []
        if len(grid) < 2:
            continue
        hrows = header_rows(grid)
        ncols = max(len(row) for row in grid)
        col_keys = column_paths(grid, hrows, ncols)
        caption = ""
        m = re.search(r"<caption>(.*?)</caption>", table.get("original_markup") or "", re.S)
        if m:
            caption = re.sub(r"<[^>]+>", " ", m.group(1))
        for r in range(len(grid)):
            row = grid[r]
            row_key = " ".join(str(x) for x in row if parse_number(x) is None)
            for c in range(min(len(row), ncols)):
                raw = str(row[c]).strip()
                if not raw:
                    continue
                value = parse_number(raw)
                cells.append({
                    "t": ti, "r": r, "c": c, "value": value, "raw": raw,
                    "is_header": r in hrows,
                    "row_key": row_key, "col_key": col_keys[c], "caption": caption,
                    "text": f"{row_key} {col_keys[c]} {caption} {raw[:60]}",
                })
    return cells


def bm25_scores(question, cells):
    docs = [toks(c["text"]) for c in cells]
    n_docs = len(docs)
    if not n_docs:
        return cells
    avgdl = sum(len(d) for d in docs) / n_docs
    df = collections.Counter()
    for d in docs:
        df.update(set(d))
    query = list(dict.fromkeys(toks(question)))
    q_low = question.lower()
    for cell, doc in zip(cells, docs):
        tf = collections.Counter(doc)
        score = 0.0
        for word in query:
            if not tf[word]:
                continue
            idf = math.log((n_docs - df[word] + 0.5) / (df[word] + 0.5) + 1.0)
            score += idf * tf[word] * 2.2 / (
                tf[word] + 1.2 * (0.25 + 0.75 * len(doc) / max(1.0, avgdl)))
        # Exact phrase bonus for capitalised / alphanumeric spans and quoted spans.
        phrases = re.findall(r"[A-Z][A-Za-z0-9&.\-]*(?:\s+[A-Z][A-Za-z0-9&.\-]*)*", question)
        phrases += re.findall(r"[A-Za-z]*\d[A-Za-z0-9]*", question)
        phrases += re.findall(r"\u201c([^\u201d]+)\u201d|\"([^\"]+)\"", question)
        flat = cell["text"].lower()
        for phrase in phrases:
            if isinstance(phrase, tuple):
                phrase = phrase[0] or phrase[1]
            phrase = phrase.strip().lower()
            if len(phrase) >= 3 and phrase in flat:
                score += 1.5
        cell["score"] = round(score, 6)
    return cells


def ordered(cells):
    return sorted(cells, key=lambda x: (-x["score"], x["t"], x["r"], x["c"]))


def top_set(cells, n):
    return {(c["t"], c["r"], c["c"]) for c in ordered(cells)[:n]}


def column_joint_top_set(cells, n):
    by_col = collections.defaultdict(list)
    for cell in cells:
        by_col[(cell["t"], cell["c"])].append(cell)
    best = None
    for key, group in by_col.items():
        chosen = ordered(group)[:n]
        value = sum(c["score"] for c in chosen)
        cand = (value, -len({c["r"] for c in chosen}), key, chosen)
        if best is None or cand[:3] > best[:3]:
            best = cand
    chosen = best[3] if best else []
    return {(c["t"], c["r"], c["c"]) for c in chosen}


def oracle_column_top_set(cells, gold):
    out = set()
    for t, c in {(t, c) for t, _, c in gold}:
        group = [x for x in cells if x["t"] == t and x["c"] == c]
        n_gold = sum(1 for gt, _, gc in gold if (gt, gc) == (t, c))
        out |= {(x["t"], x["r"], x["c"]) for x in ordered(group)[:n_gold]}
    return out


def gold_ranks(cells, gold):
    order = ordered(cells)
    ranks = {}
    for i, cell in enumerate(order, 1):
        key = (cell["t"], cell["r"], cell["c"])
        if key in gold and key not in ranks:
            ranks[key] = i
    return [ranks.get(g, 10 ** 9) for g in gold]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    annotations = [json.loads(line) for line in open(ANN)]
    qa = {json.loads(line)["qid"]: json.loads(line) for line in open(QA)}
    cache = {}
    rows = []
    for record in annotations:
        qid = record["qid"]
        doc = qa[qid]["doc_id"]
        question = qa[qid]["question"]
        value_cells = [
            c for c in (record["annotation"].get("cell_values") or [])
            if c.get("role") in VALUE_ROLES
        ]
        if not value_cells:
            continue
        if doc not in cache:
            cache[doc] = tables_for(doc)
        tables = cache[doc]
        gold, misaligned = [], 0
        for cell in value_cells:
            ti, ri, ci = cell.get("table_id"), cell.get("row_idx"), cell.get("col_idx")
            if (not isinstance(ti, int) or not (1 <= ti <= len(tables))
                    or ri is None or ci is None):
                misaligned += 1
                continue
            grid = tables[ti - 1].get("grid_con") or []
            if ri >= len(grid) or ci >= len(grid[ri]) or norm(grid[ri][ci]) != norm(cell.get("value")):
                misaligned += 1
                continue
            gold.append((ti, ri, ci))
        base = {
            "qid": qid, "doc": doc, "question": question,
            "answer": qa[qid]["answer"],
            "gold_answer_numeric": parse_number(qa[qid]["answer"]),
            "case_name": qa[qid]["case_name"], "level": qa[qid]["level"],
            "category": qa[qid]["category"], "n_tables": len(tables),
            "n_value_cells": len(value_cells), "misaligned": misaligned,
            "gold_value_numeric": sum(1 for c in value_cells
                                      if parse_number(c.get("value")) is not None),
        }
        if misaligned or not gold:
            rows.append(base | {"clean": False})
            continue
        cells = bm25_scores(question, cell_universe(tables))
        gold_set = set(gold)
        universe = {(c["t"], c["r"], c["c"]) for c in cells}
        ranks = sorted(gold_ranks(cells, gold))
        n = len(gold_set)
        contain = {k: int(ranks[-1] <= k) for k in (1, 3, 5, 10, 20, 50)}
        row = base | {
            "clean": True, "universe_size": len(cells),
            "gold": sorted(gold_set),
            "gold_cols": sorted({(t, c) for t, _, c in gold_set}),
            "gold_tables": sorted({t for t, _, _ in gold_set}),
            "gold_in_universe": len(gold_set & universe), "n_gold": n,
            "gold_ranks": ranks, "contain": contain,
            "single_column": len({(t, c) for t, _, c in gold_set}) == 1,
            "single_table": len({t for t, _, _ in gold_set}) == 1,
            "independent_exact": top_set(cells, n) == gold_set,
            "column_joint_exact": column_joint_top_set(cells, n) == gold_set,
            "oracle_column_exact": oracle_column_top_set(cells, gold_set) == gold_set,
            "top_cells": [
                {"t": c["t"], "r": c["r"], "c": c["c"], "score": c["score"]}
                for c in ordered(cells)[:min(50, max(20, n))]
            ],
        }
        rows.append(row)
    with (OUT / "s1_binding_rows.jsonl").open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    clean = [r for r in rows if r.get("clean")]
    summary = {
        "n_all": len(rows), "n_clean": len(clean),
        "n_numeric_gold": sum(1 for r in clean if r["gold_answer_numeric"] is not None),
        "gold_in_universe": sum(1 for r in clean if r["gold_in_universe"] == r["n_gold"]),
        "containment": {k: sum(r["contain"][k] for r in clean)
                        for k in (1, 3, 5, 10, 20, 50)},
        "independent_exact": sum(r["independent_exact"] for r in clean),
        "column_joint_exact": sum(r["column_joint_exact"] for r in clean),
        "oracle_column_exact": sum(r["oracle_column_exact"] for r in clean),
        "single_column": sum(r["single_column"] for r in clean),
        "single_table": sum(r["single_table"] for r in clean),
        "by_case": {},
    }
    for case in collections.Counter(r["case_name"] for r in clean):
        sub = [r for r in clean if r["case_name"] == case]
        summary["by_case"][case] = {
            "n": len(sub),
            "contain10": sum(r["contain"][10] for r in sub),
            "independent_exact": sum(r["independent_exact"] for r in sub),
            "column_joint_exact": sum(r["column_joint_exact"] for r in sub),
            "oracle_column_exact": sum(r["oracle_column_exact"] for r in sub),
            "single_column": sum(r["single_column"] for r in sub),
        }
    (OUT / "s1_binding_summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "by_case"}, indent=1))
    for case, v in sorted(summary["by_case"].items(), key=lambda kv: -kv[1]["n"]):
        print(f"{v['n']:4d} c10={v['contain10']:3d} ind={v['independent_exact']:3d} "
              f"joint={v['column_joint_exact']:3d} orac={v['oracle_column_exact']:3d}  {case}")


if __name__ == "__main__":
    main()