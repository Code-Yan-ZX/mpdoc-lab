"""Run image-only QA and published OvisOCR3 reconstruction on the frozen candidate pages."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
from time import perf_counter

from bs4 import BeautifulSoup
import httpx
from PIL import Image
import pymupdf

from src.t053.runtime import sha
from src.t081.pair_rules import CAPTION, PROSE_VERB
from src.t083.scope import ART, Query, key, put_json, read_records, scope_records, visible

OVIS = ART / "OvisOCR3"
RENDER_DPI = 100
VISUAL_MAX_TOKENS = 1200
OVIS_MAX_TOKENS = 16384
BASELINE_NAME = "ovis3_reconstruct_then_slice"
DIRECT_NAME = "qwen_image_direct"
VISUAL_RULE = ("Return one JSON object with keys count and rows. Count is an integer. "
               "For each counted data row give its physical PDF page number and a short exact visible row label "
               "in rows, as {\"page\": 1, \"label\": \"...\"}. Include all counted rows. "
               "Use the page labels above the images to distinguish physical PDF page numbers. "
               "Put any analysis outside the JSON, then give the final JSON in a fenced json block.")
TABLE_BLOCK = re.compile(r"<table\b[^>]*>.*?</table\s*>", re.I | re.S)


def vendor_module():
    name = "ovis_document_crosspage"
    spec = importlib.util.spec_from_file_location(name, OVIS / "document_crosspage.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def images(case):
    folder = ART / "candidate_images" / case["id"]
    folder.mkdir(parents=True, exist_ok=True)
    path = Path(case["pdf"])
    if sha(path) != case["pdf_sha256"]:
        raise ValueError(f"PDF hash mismatch: {case['id']}")
    result = {}
    with pymupdf.open(path) as pdf:
        for number in case["pages"]:
            target = folder / f"p{number:04d}_{RENDER_DPI}dpi.png"
            if not target.exists():
                pdf[number - 1].get_pixmap(dpi=RENDER_DPI, colorspace=pymupdf.csRGB, alpha=False).save(target)
            result[number] = target
    return result


def image_message(path):
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," +
                                              base64.b64encode(Path(path).read_bytes()).decode("ascii")}}


def do_request(client, url, body, paths, archive):
    start = perf_counter()
    try:
        response = client.post(url, json=body)
    except httpx.HTTPError as error:
        failure = {"http_status": None, "error": str(error), "type": type(error).__name__}
    else:
        try:
            decoded = response.json()
        except ValueError:
            decoded = {"non_json": response.text}
        failure = {"http_status": response.status_code, "body": decoded}
    sizes = []
    for path in paths:
        with Image.open(path) as image:
            sizes.append(image.width * image.height)
    record = {"seconds": perf_counter() - start, "image_pixels": sizes,
              "image_sha256": [sha(Path(path)) for path in paths],
              "input_sha256": hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()} | failure
    saved = {k: v for k, v in body.items() if k != "messages"}
    saved["messages"] = [{"role": msg["role"], "content": [block if block["type"] == "text"
                          else {"type": "image_url", "image_path": str(next_path)}
                          for block, next_path in message_paths(msg["content"], paths)]} for msg in body["messages"]]
    put_json(archive, {"request": saved, "response": record})
    if record.get("http_status") != 200:
        return "", "error", record
    try:
        choice = record["body"]["choices"][0]
        return choice["message"]["content"] or "", choice["finish_reason"], record
    except (TypeError, KeyError, IndexError):
        return "", "error", record


def message_paths(blocks, paths):
    stream = iter(paths)
    for block in blocks:
        yield block, next(stream) if block["type"] == "image_url" else None


def cost(record):
    body = record.get("body", {})
    return {"calls": 1, "image_reads": len(record["image_pixels"]), "pixels": sum(record["image_pixels"]),
            "usage": body.get("usage"), "seconds": record["seconds"]}


def direct(case, paths, client, url, folder):
    output = []
    image_blocks = []
    for page, path in paths.items():
        image_blocks.extend(({"type": "text", "text": f"Physical PDF page {page}"}, image_message(path)))
    for question in case["questions"]:
        content = image_blocks + [{"type": "text", "text": question["question"] + "\n" + VISUAL_RULE}]
        payload = {"model": "docmemo-model", "messages": [{"role": "user", "content": content}],
                   "temperature": 0, "max_tokens": VISUAL_MAX_TOKENS, "seed": 83,
                   "chat_template_kwargs": {"enable_thinking": False}}
        raw, finish, record = do_request(client, url, payload, list(paths.values()),
                                         folder / f"{question['qid']}.json")
        status, count, rows = "ok", None, []
        try:
            fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.I | re.S)
            parsed = json.loads(fenced[-1] if fenced else raw.strip())
            count = parsed["count"]
            if not isinstance(parsed["rows"], list) or type(count) is not int or count < 0 or finish != "stop":
                raise ValueError("Incomplete model result")
            for i, row in enumerate(parsed["rows"], 1):
                if not isinstance(row, dict) or type(row.get("page")) is not int or not isinstance(row.get("label"), str):
                    rows.append({"id": f"D{i}", "cells": []})
                else:
                    rows.append({"id": f"D{i}", "page": row["page"], "cells": [{"text": row["label"]}]})
        except (ValueError, KeyError, TypeError):
            status = "invalid_json" if finish == "stop" else f"finish_{finish}"
        output.append({"qid": question["qid"], "arm": DIRECT_NAME, "status": status,
                       "answer": count if status == "ok" else None, "included_rows": rows,
                       "finish_reason": finish, "cost": cost(record)})
    return output


def table_rows(html, table_id, pages):
    table = BeautifulSoup(html, "html.parser").find("table")
    if table is None:
        return []
    rows = []
    inherited = []
    for index, row in enumerate(table.find_all("tr"), 1):
        cells = row.find_all(["td", "th"], recursive=False)
        visible_cells = [{"text": cell.get_text(" ", strip=True)} for cell in cells]
        current = [value for left, value in inherited if left > 0]
        inherited = [(left-1, value) for left, value in inherited if left > 1]
        for cell, value in zip(cells, visible_cells, strict=True):
            try:
                count = int(cell.get("rowspan", 1))
            except (ValueError, TypeError):
                count = 1
            if count > 1:
                inherited.append((count-1, value))
        if row.find_parent("thead") is not None or not any(cell.name == "td" for cell in cells):
            continue
        rows.append({"id": f"{table_id}R{index}", "source_pages": pages, "cells": visible_cells + current})
    return rows


def ovis_tables(folder, case, result):
    groups = result["merged_tables"]
    tables = []
    pages = case["pages"]
    for i in range(1, result["parsed_pages"] + 1):
        path = folder / "pages" / f"page_{i:04d}.md"
        html = path.read_text(encoding="utf-8").replace("../page_", "page_")
        matches = list(TABLE_BLOCK.finditer(html))
        for j, match in enumerate(matches):
            table = match[0]
            group = next((g for g in groups if g["html"].strip() == table.strip()), None)
            provenance = [pages[n-1] for n in group["source_pages"]] if group else [pages[i-1]]
            before = html[matches[j-1].end() if j else 0:match.start()]
            after = html[match.end():matches[j+1].start() if j+1 < len(matches) else len(html)]
            for page_part in ([] if not group else [n for n in group["source_pages"] if n != i]):
                original = folder / "stage1" / f"page_{page_part:04d}" / "projected.md"
                if original.exists():
                    original_text = original.read_text()
                    original_tables = list(TABLE_BLOCK.finditer(original_text))
                    if original_tables:
                        first_stop = original_tables[0].end()
                        following = original_tables[1].start() if len(original_tables) > 1 else len(original_text)
                        after = original_text[first_stop:following] + "\n" + after
            captions = []
            lookups = (("above", before.splitlines()[-6:][::-1]), ("below", after.splitlines()[:6]))
            for side, lines in lookups:
                for distance, line in enumerate(line for line in lines if line.strip()):
                    line = key(BeautifulSoup(line.lstrip("# "), "html.parser").get_text(" "))
                    fit = CAPTION.match(line)
                    if fit and not PROSE_VERB.match(line[fit.end(1):]):
                        captions.append({"number": fit[1], "distance": distance, "side": side})
            id_ = f"O{i}T{j+1}"
            tables.append({"id": id_, "pages": provenance, "captions": captions,
                           "rows": table_rows(table, id_, provenance)})
    return tables


def ovis(case, paths, client, url, folder, vendor):
    if any(right != left + 1 for left, right in zip(paths, list(paths)[1:])):
        raise ValueError("Ovis only accepts adjacent candidate pages in this protocol")
    requests = []

    def backend(image_paths, prompt, request_folder, stage):
        content = [image_message(path) for path in image_paths] + [{"type": "text", "text": prompt}]
        payload = {"model": "ovisocr3", "messages": [{"role": "user", "content": content}],
                   "max_tokens": OVIS_MAX_TOKENS, "temperature": 0.0,
                   "chat_template_kwargs": {"enable_thinking": False},
                   "mm_processor_kwargs": {"images_kwargs": {"min_pixels": 448*448, "max_pixels": 2880*2880}}}
        raw, finish, event = do_request(client, url, payload, image_paths, request_folder / "wire.json")
        requests.append(cost(event) | {"stage": stage})
        return raw, finish

    error = None
    try:
        result = vendor.reconstruct_document([str(path) for path in paths.values()], folder, model_path=OVIS,
                                             stage1_prompt="document_structured", backend=backend)
    except RuntimeError as failure:
        error = str(failure)
        result_path = folder / "result.json"
        result = json.loads(result_path.read_text()) if result_path.exists() else {}
    tables = ovis_tables(folder, case, result) if result else []
    output = []
    for question in case["questions"]:
        query = Query.read(question["question"])
        ranked = [(t, cap, (cap["distance"], cap["side"] != "above"))
                  for t in tables for cap in t["captions"] if cap["number"] == query.table]
        best = min(ranked, key=lambda item: item[2], default=None)
        chain = [best[0]["id"]] if best else []
        record = scope_records(query, chain, lambda _: (best[0]["rows"], {"pixels": 0}), BASELINE_NAME)
        output.append(record | {"qid": question["qid"], "cost": {"shared_document_calls": requests},
                                "parser_status": result.get("status"), "parser_error": result.get("error") or error})
    return output, [{"id": t["id"], "pages": t["pages"], "captions": t["captions"], "body_rows": len(t["rows"])} for t in tables]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("direct", "ovis"), required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cases = [visible(row) for row in read_records(args.inputs)]
    folder = ART / args.output.stem
    folder.mkdir()
    vendor = vendor_module() if args.mode == "ovis" else None
    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"

    def run(case):
        paths = images(case)
        with httpx.Client(timeout=600, trust_env=False) as client:
            if vendor:
                output, tables = ovis(case, paths, client, url, folder / case["id"], vendor)
                return {"id": case["id"], "predictions": output, "tables": tables}
            return {"id": case["id"], "predictions": direct(case, paths, client, url, folder / case["id"])}

    with args.output.open("x", encoding="utf-8") as output, ThreadPoolExecutor(args.workers) as pool:
        for index, row in enumerate(pool.map(run, cases), 1):
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
            print(f"{index}/{len(cases)} {row['id']}", flush=True)


if __name__ == "__main__":
    main()
