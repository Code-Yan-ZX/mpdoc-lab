"""T105 E30: MinerU2.5 on QA images for the simple-sum family.

Companion to E29. Parses the 40 sum questions' released QA images, sums the named column,
and reports simple vs subset/conditional questions separately.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, ".")
from src.t105.e29_mineru_order import IMG, MODEL, num, table_rows, toks  # noqa: E402

ROOT = Path("research/results/T104")
OUT = Path("research/results/T105")
CACHE = OUT / "mineru_sum_qa"
COND = re.compile(r"first \w+|at least|at most|greater|less|where|only those|whose|"
                  r"for .*categories|for the rows|among|excluding|includ|subgroup|filter",
                  re.I)


def parse_phase(limit=None):
    from PIL import Image
    from mineru_vl_utils import MinerUClient
    questions = {json.loads(line)["qid"]: json.loads(line)
                 for line in open("/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/data/test.jsonl")}
    rows = json.load(open(ROOT / "pubtables_sum_policy40.json"))
    if limit:
        rows = rows[:limit]
    client = MinerUClient(backend="transformers", model_path=MODEL, use_tqdm=False)
    for item in rows:
        q = questions.get(item["qid"])
        if not q:
            continue
        for pid in q.get("evidence_pages") or []:
            match = re.search(r"_page_(\d+)$", pid)
            if not match:
                continue
            page = match.group(1)
            path = IMG / q["doc_id"] / f"page_{page}.jpg"
            cache = CACHE / f"{item['qid']}__{page}.json"
            if not path.exists() or cache.exists():
                continue
            image = Image.open(path).convert("RGB")
            result = client.two_step_extract(image)
            blocks = (getattr(result, "blocks", None)
                      or getattr(result, "layout_result", None) or result)
            if not isinstance(blocks, (list, tuple)):
                blocks = []
            serial = []
            for block in blocks:
                if isinstance(block, dict):
                    btype = block.get("type")
                    content = block.get("content", "") or block.get("text", "")
                else:
                    btype = getattr(block, "type", None)
                    content = getattr(block, "content", "") or getattr(block, "text", "")
                serial.append({"type": btype, "content": str(content)})
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps({"qid": item["qid"], "page": page,
                                         "blocks": serial}, ensure_ascii=False))
            print("cached", cache.name, flush=True)


def eval_phase():
    rows = json.load(open(ROOT / "pubtables_sum_policy40.json"))
    out = []
    for item in rows:
        tables = []
        caches = sorted(CACHE.glob(f"{item['qid']}__*.json"),
                        key=lambda p: int(p.stem.split("__")[-1]))
        for cache in caches:
            data = json.loads(cache.read_text())
            for block in data["blocks"]:
                if block.get("type") == "table" and "<table" in block.get("content", ""):
                    tables.extend(table_rows(block["content"]))
        if not tables:
            out.append({"qid": item["qid"], "gold": item["answer"], "value": None,
                        "reason": "no_table"})
            continue
        best = (0.0, None, None)
        for ri, row in enumerate(tables):
            for ci, cell in enumerate(row):
                ht, qt = toks(cell), toks(item["question"])
                if ht:
                    score = len(ht & qt) / len(ht)
                    if score > best[0]:
                        best = (score, ri, ci)
        if best[2] is None or best[0] < 0.5:
            out.append({"qid": item["qid"], "gold": item["answer"], "value": None,
                        "reason": "no_column"})
            continue
        _, header_row, ci = best
        values = []
        for ri, row in enumerate(tables):
            if ri == header_row or ci >= len(row):
                continue
            value = num(row[ci])
            if value is not None:
                values.append(value)
        out.append({"qid": item["qid"], "gold": item["answer"],
                    "value": sum(values) if values else None,
                    "header": tables[header_row][ci] if ci < len(tables[header_row]) else None,
                    "n_values": len(values),
                    "conditional": bool(COND.search(item["question"]))})

    def correct(value, gold):
        try:
            return value is not None and abs(float(value) - float(
                str(gold).replace(",", ""))) <= max(1e-6, 1e-4 * abs(float(gold)))
        except Exception:
            return False

    summary = {}
    for label, sub in (("simple", [r for r in out if not r.get("conditional")]),
                       ("conditional", [r for r in out if r.get("conditional")]),
                       ("all", out)):
        ok = [r for r in sub if correct(r["value"], r["gold"])]
        summary[label] = {"n": len(sub), "answered": sum(1 for r in sub if r["value"] is not None),
                          "correct": len(ok),
                          "accuracy": round(len(ok) / len(sub), 4) if sub else None}
    (OUT / "e30_mineru_sum.json").write_text(json.dumps(
        {"summary": summary, "rows": out}, indent=1) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parse", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.parse:
        parse_phase(args.limit)
    else:
        eval_phase()


if __name__ == "__main__":
    main()