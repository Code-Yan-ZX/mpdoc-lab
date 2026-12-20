"""Row-cell obligations on MinerU grids (Project B parser increment).

Reads cached MinerU page blocks (src.t104.mineru_batch_parse), converts each table's
HTML into the same cell schema used for POTATR (header/column_nums/row_nums), then runs
the identical Qwen3.5-9B row/column selection prompt as src.t104.pubtables_cell.

Run with the T061 env (transformers 5.3 / Qwen3.5-9B), after GPU parsing is finished:
  CUDA_VISIBLE_DEVICES=0 /DataDisk2/yzx/doct/artifacts/T061/env/bin/python \
      -m src.t104.pubtables_cell_mineru [--limit N]
"""
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

import torch

ROOT = Path("research/results/T104")
PAGES = ROOT / "mineru_pages"
LLM = "/home/yzx/doct/artifacts/models/Qwen3.5-9B"

PROMPT = """A multi-page table answers this question:
{q}

Column headers (index -> labels):
{headers}
Rows (id -> label):
{rows}

Choose the column (return its exact header text) and the two row ids the question
compares. Return only JSON: {{"column_name": "<exact header>", "row_a": <id>,
"row_b": <id>, "op": "diff"|"ratio"}}"""
STOP = set("the a an of in on for to and or is are was were what which how many much according table column row value values total all".split())


def toks(s):
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) > 1 and w not in STOP}


def num(s):
    s = str(s).replace(",", "").replace("−", "-").replace("–", "-").strip()
    m = re.fullmatch(r"-?\d+(?:\.\d+)?", s)
    return float(m.group(0)) if m else None


class TableHTML(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables = []
        self.table = None
        self.row = None
        self.cell = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "table":
            self.table = []
            self.tables.append(self.table)
        elif tag == "tr" and self.table is not None:
            self.row = []
            self.table.append(self.row)
        elif tag in ("td", "th") and self.row is not None:
            self.cell = {"text": "", "colspan": int(a.get("colspan") or 1), "rowspan": int(a.get("rowspan") or 1)}
            self.row.append(self.cell)

    def handle_endtag(self, tag):
        if tag in ("td", "th"):
            self.cell = None
        elif tag == "tr":
            self.row = None
        elif tag == "table":
            self.table = None

    def handle_data(self, data):
        if self.cell is not None:
            self.cell["text"] += data


def expand(table):
    occupied = {}
    for r, row in enumerate(table):
        c = 0
        for cell in row:
            while (r, c) in occupied:
                c += 1
            txt = re.sub(r"\s+", " ", cell["text"]).strip()
            for dr in range(cell["rowspan"]):
                for dc in range(cell["colspan"]):
                    occupied[(r + dr, c + dc)] = txt
            c += cell["colspan"]
    if not occupied:
        return []
    nrow = max(r for r, _ in occupied) + 1
    ncol = max(c for _, c in occupied) + 1
    return [dict((c, occupied[(r, c)]) for c in range(ncol) if (r, c) in occupied) for r in range(nrow)]


def table_cells(grid):
    """Convert an expanded HTML grid into POTATR-style header/body cells."""
    if len(grid) < 2:
        return []
    def numeric_count(row):
        return sum(1 for c, t in row.items() if c >= 1 and (num(t) is not None or t.lower() in {"n/a", "-"}))

    def is_section(row):
        vals = [v for v in row.values() if v]
        return bool(vals) and len(set(vals)) == 1 and not any(num(v) is not None for v in vals)
    data_start = None
    for r, row in enumerate(grid):
        if len(row) > 1 and numeric_count(row) >= 2:
            data_start = r
            break
    if data_start is None:
        return []
    cells = []
    section = ""
    kind = ""
    special = False
    if data_start >= 2:
        # MinerU sometimes miscounts a group colspan (e.g. 4+2 instead of 3+3).
        # Realign group labels by the repeated sub-header cycle, which follows the
        # true column layout.
        sub = grid[1]
        cols = sorted(c for c in sub if c > 0)  # exclude the row-label column
        seq = [sub[c] for c in cols]
        n = len(seq)
        period = None
        for k in range(1, n):
            if n % k == 0 and n // k > 1 and all(seq[i] == seq[i % k] for i in range(n)):
                period = k
                break
        if period:
            groups = []
            for c in cols:
                v = grid[0].get(c)
                if v and v not in groups:
                    groups.append(v)
            if len(groups) == n // period:
                if grid[0].get(0):
                    kind = grid[0][0]
                    cells.append({"header": True, "cell_text": kind, "column_nums": [0], "row_nums": []})
                for idx, c in enumerate(cols):
                    cells.append({"header": True, "cell_text": groups[idx // period], "column_nums": [c], "row_nums": []})
                    cells.append({"header": True, "cell_text": seq[idx], "column_nums": [c], "row_nums": []})
                special = True
    if special:
        for r in range(2, data_start):
            row = grid[r]
            if is_section(row):
                section = (row.get(0) or "").strip()
    else:
        for r in range(data_start):
            row = grid[r]
            if is_section(row):
                section = (row.get(0) or "").strip()
                continue
            for c, txt in row.items():
                if txt:
                    cells.append({"header": True, "cell_text": txt, "column_nums": [c], "row_nums": []})
    seen_data = False
    for r in range(data_start, len(grid)):
        row = grid[r]
        label = (row.get(0) or "").strip()
        if not label and (row.get(1) or "").strip():
            label = row[1].strip()
        numeric = {c: t for c, t in row.items() if c >= 1 and num(t) is not None}
        if is_section(row):
            # a spanning section row, e.g. "Model after Stepwise Selection"
            section = label
            continue
        if not numeric and not seen_data:
            continue
        seen_data = True
        prefix = " / ".join(x for x in (kind, section) if x)
        label_cell = f"[{prefix}] {label}" if prefix else label
        for c, txt in row.items():
            if c == 0:
                if txt:
                    cells.append({"header": False, "cell_text": label_cell, "column_nums": [0], "row_nums": [r], "label": True})
                continue
            if c == 1 and not (row.get(0) or "").strip() and txt:
                cells.append({"header": False, "cell_text": label_cell, "column_nums": [1], "row_nums": [r], "label": True})
                continue
            if num(txt) is not None or txt.lower() in {"n/a", "-"}:
                cells.append({"header": False, "cell_text": txt, "column_nums": [c], "row_nums": [r]})
    return cells


def page_cells(doc_id, page_no):
    path = PAGES / doc_id / f"page_{page_no:04d}.json"
    if not path.exists():
        return None
    d = json.load(open(path))
    cells = []
    for b in d.get("blocks", []):
        if b.get("type") != "table":
            continue
        p = TableHTML()
        p.feed(b.get("content") or "")
        for t in p.tables:
            candidate = table_cells(expand(t))
            # one table per page: keep the largest, so a stray inline table's
            # header labels cannot pollute the main table's column indices
            if len(candidate) > len(cells):
                cells = candidate
    return cells


def main():
    limit = None
    if "--limit" in sys.argv:
        limit = int(sys.argv[sys.argv.index("--limit") + 1])
    questions = json.load(open(ROOT / "pubtables_cell_full.json"))
    if "--qid" in sys.argv:
        qid = sys.argv[sys.argv.index("--qid") + 1]
        questions = [x for x in questions if x["qid"] == qid]
    if limit:
        questions = questions[:limit]

    from transformers import AutoModelForImageTextToText, AutoProcessor
    lm = AutoModelForImageTextToText.from_pretrained(LLM, torch_dtype=torch.bfloat16, device_map="cuda:0")
    lp = AutoProcessor.from_pretrained(LLM)

    out = []
    for x in questions:
        pages = [p for p in x["pages"] if isinstance(p, int) and p > 0]
        headers, row_texts, row_vals = {}, {}, {}
        used_pages = []
        for p in pages:
            cells = page_cells(x["doc_id"], p)
            if cells is None:
                continue
            used_pages.append(p)
            grid = {}
            for c in cells:
                txt = (c.get("cell_text") or "").strip()
                cols = c.get("column_nums") or []
                rows_ = c.get("row_nums") or []
                if c.get("header") and cols:
                    for ci in cols:
                        if txt:
                            headers.setdefault(ci, []).append(txt)
                elif cols and not c.get("label"):
                    for ri in rows_:
                        for ci in cols:
                            grid.setdefault(ri, {}).setdefault(ci, []).append(txt)
            # row labels come from labelled cells; keep one label per row
            labels = {}
            for c in cells:
                if c.get("label") and c.get("row_nums"):
                    labels[c["row_nums"][0]] = (c.get("cell_text") or "").strip()
            for ri, cells_ in grid.items():
                label = labels.get(ri, "")
                if label:
                    row_texts.setdefault((p, ri), label)
                for ci, vals in cells_.items():
                    for t in vals:
                        v = num(t)
                        if v is not None:
                            row_vals.setdefault((p, ri), {}).setdefault(ci, []).append(v)
        for ci in headers:
            labels = list(dict.fromkeys(headers[ci]))
            comp = " ".join(labels)
            if comp and comp not in labels:
                labels.append(comp)  # disambiguate "CR HR" vs the bare "HR" label
            headers[ci] = labels
        hlist = [{"index": ci, "labels": v} for ci, v in sorted(headers.items())]
        row_ids = {i: key for i, key in enumerate(row_texts)}
        row_list = [{"id": i, "label": row_texts[key][:100]} for i, key in row_ids.items()]
        if "--debug" in sys.argv:
            print("HEADERS", json.dumps(hlist, ensure_ascii=False), flush=True)
            print("ROWS", json.dumps(row_list, ensure_ascii=False), flush=True)
            print("VALUES", {str(k): v for k, v in list(row_vals.items())[:3]}, flush=True)
        msg = lp.apply_chat_template(
            [{"role": "user", "content": [{"type": "text", "text": PROMPT.format(q=x["question"], headers=json.dumps(hlist, ensure_ascii=False), rows=json.dumps(row_list, ensure_ascii=False))}]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp = lp(text=msg, return_tensors="pt").to("cuda:0")
        with torch.no_grad():
            o = lm.generate(**inp, max_new_tokens=80, do_sample=False)
        raw = lp.tokenizer.decode(o[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        m = re.search(r"\{.*\}", raw, re.S)
        sch = None
        if m:
            try:
                sch = json.loads(m.group(0))
            except Exception:
                sch = None
        cname = str(sch.get("column_name", "")) if sch else ""
        def to_key(v):
            try:
                return row_ids.get(int(v))
            except Exception:
                return None
        ra = to_key(sch.get("row_a")) if sch else None
        rb = to_key(sch.get("row_b")) if sch else None
        op = sch.get("op") if sch else None
        def col_index(page, name):
            best = (0, None)
            for ci, labels_ in headers.items():
                for lab in labels_:
                    if name and (name.lower() in lab.lower() or lab.lower() in name.lower()):
                        sc = len(set(re.findall(r"[a-z0-9]+", name.lower())) & set(re.findall(r"[a-z0-9]+", lab.lower())))
                        if sc > best[0]:
                            best = (sc, ci)
            return best[1]
        def value_for(key, name):
            page, ri = key
            ci = col_index(page, name)
            if ci is None:
                return None
            v = (row_vals.get(key) or {}).get(ci)
            return v[0] if v else None
        value = None
        if ra is not None and rb is not None and cname:
            a = value_for(ra, cname)
            b = value_for(rb, cname)
            if a is not None and b is not None:
                if op == "ratio":
                    value = a / b if b else None
                else:
                    value = a - b
        out.append({"qid": x["qid"], "doc_id": x["doc_id"], "question": x["question"],
                    "answer": x["answer"], "pages": used_pages, "schema": sch,
                    "row_a": row_texts.get(ra) if ra else None, "row_b": row_texts.get(rb) if rb else None,
                    "column": cname, "value": value})
        print(f"{x['qid']} col={cname!r} rows={ra},{rb} -> {value} gold={x['answer']}", flush=True)
    json.dump(out, open(ROOT / "pubtables_cell_mineru.json", "w"), indent=1)
    correct = 0
    valid = 0
    for r in out:
        try:
            gold = float(str(r["answer"]).replace(",", "")); val = r["value"]
            if val is None:
                continue
            valid += 1
            if abs(val - gold) <= max(0.01 * abs(gold), 0.01):
                correct += 1
        except Exception:
            pass
    print(f"answered {valid}/{len(out)} correct {correct}", flush=True)


if __name__ == "__main__":
    main()