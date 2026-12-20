"""T105 E29: MinerU2.5 on the released QA images for the order-stat family.

MinerU2.5-1.2B (via mineru_vl_utils) parses each QA page image into layout blocks with
table HTML. This is a deployable parser on the **correct** image version; the gold grids
(E23) are the ceiling.

Phase 1 (`--parse`): cache blocks per qid/page under research/results/T105/mineru_qa/.
Phase 2 (default): parse the cached table HTML, select the question's column, compute the
order statistic, and compare with the gold answer.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path("research/results/T104")
OUT = Path("research/results/T105")
CACHE = OUT / "mineru_qa"
IMG = Path("/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/images")
MODEL = "/DataDisk2/yzx/doct/artifacts/models/MinerU2.5-2509-1.2B"
STOP = set("the a an of in on for to and or is are was were what which how many much "
           "according table column row value values total all under".split())


def toks(text):
    return {w for w in re.findall(r"[a-z0-9]+", str(text).lower())
            if len(w) > 1 and w not in STOP}


def num(text):
    text = str(text).replace(",", "").replace("$", "").replace("%", "").strip()
    text = re.sub(r"<[^>]+>", "", text)
    if not re.fullmatch(r"-?\d+(?:\.\d+)?", text):
        return None
    return float(text)


def parse_phase(limit=None):
    from PIL import Image
    from mineru_vl_utils import MinerUClient
    questions = {json.loads(line)["qid"]: json.loads(line)
                 for line in open("/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/data/test.jsonl")}
    rows = json.load(open(ROOT / "pubtables_extremes.json"))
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


def table_rows(html):
    rows = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", html, re.S | re.I):
        cells = [re.sub(r"<[^>]+>", " ", c) for c in
                 re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr, re.S | re.I)]
        rows.append([re.sub(r"\s+", " ", c).strip() for c in cells])
    return rows


def eval_phase():
    rows = json.load(open(ROOT / "pubtables_extremes.json"))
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
        op = item.get("op") or "max_minus_second"
        value = None
        ordered = sorted(values, reverse=True)
        if len(ordered) >= 2:
            if op == "max_minus_second":
                value = ordered[0] - ordered[1]
            elif op == "max_div_second":
                value = ordered[0] / ordered[1] if ordered[1] else None
            elif op == "max_minus_min":
                value = ordered[0] - ordered[-1]
        out.append({"qid": item["qid"], "gold": item["answer"], "value": value,
                    "header": tables[header_row][ci] if ci < len(tables[header_row]) else None,
                    "n_values": len(values), "op": op})

    def correct(value, gold):
        try:
            return value is not None and abs(float(value) - float(
                str(gold).replace(",", ""))) <= max(1e-6, 1e-4 * abs(float(gold)))
        except Exception:
            return False

    ok = [r for r in out if correct(r["value"], r["gold"])]
    summary = {"n": len(out), "answered": sum(1 for r in out if r["value"] is not None),
               "correct": len(ok),
               "accuracy": round(len(ok) / len(out), 4) if out else None}
    (OUT / "e29_mineru_order.json").write_text(json.dumps(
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