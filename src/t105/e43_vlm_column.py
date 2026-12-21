"""T105 E43: VLM self-schema column listing + programmatic execution.

The parser arms (E29/E30) use MinerU to extract a column and then execute the operation.
A fair objection is that the VLM was never asked to do the same: E39 asks for the final
answer directly. This experiment asks the same Qwen2.5-VL-3B to **list every numeric value
in the question's column**; the operation is then executed programmatically. If the VLM
lists the column accurately, the parser's advantage is composition, not extraction. If it
does not, the parser is doing real work.

Subset: the first 10 order-statistic and first 10 sum questions (same subset as the 8B
general-reader check). Outputs: e43_vlm_column.json.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, ".")
from src.t105.e21_vlm_images import IMG  # noqa: E402

ROOT = Path("research/results/T104")
OUT = Path("research/results/T105")
DEFAULT_MODEL = "/home/yzx/doct/artifacts/models/Qwen2.5-VL-3B-Instruct"
PROMPT = """These images are pages from a document. Question:
{q}

Find the table column the question refers to. List every numeric value in that column,
including values on continuation pages, in the order they appear. Do not compute anything.
Return only JSON: {{"column": "<header>", "values": [<numbers>]}}"""


def image_paths(q):
    paths = []
    for pid in q.get("evidence_pages") or []:
        match = re.search(r"page_(\d+)$", pid)
        if not match:
            continue
        path = IMG / q["doc_id"] / f"page_{match.group(1)}.jpg"
        if path.exists():
            paths.append(path)
    return paths


def parse_values(raw):
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        return [], None
    try:
        data = json.loads(match.group(0))
    except Exception:
        return [], None
    values = []
    for value in data.get("values") or []:
        try:
            values.append(float(str(value).replace(",", "").replace("$", "").strip("%")))
        except Exception:
            continue
    return values, data.get("column")


def execute(op, values):
    if not values:
        return None
    if op == "sum":
        return sum(values)
    ordered = sorted(values, reverse=True)
    if len(ordered) < 2:
        return None
    if op == "max_minus_second":
        return ordered[0] - ordered[1]
    if op == "max_div_second":
        return ordered[0] / ordered[1] if ordered[1] else None
    if op == "max_minus_min":
        return ordered[0] - ordered[-1]
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--max-width", type=int, default=900)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--out", type=str, default="e43_vlm_column")
    args = parser.parse_args()
    rows = []
    for name in ("pubtables_extremes.json", "pubtables_sum_policy40.json"):
        for row in json.load(open(ROOT / name))[: args.limit]:
            rows.append({**row, "family": "order" if "extreme" in name else "sum"})
    qmap = {json.loads(line)["qid"]: json.loads(line)
            for line in open("/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/data/test.jsonl")}
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map=args.device)
    processor = AutoProcessor.from_pretrained(args.model)
    out = []
    started = time.time()
    for i, row in enumerate(rows):
        q = qmap.get(row["qid"])
        if not q:
            continue
        paths = image_paths(q)
        if not paths:
            continue
        images = []
        for path in paths:
            image = Image.open(path).convert("RGB")
            if image.width > args.max_width:
                image = image.resize((args.max_width,
                                      int(image.height * args.max_width / image.width)))
            images.append(image)
        content = [{"type": "image", "image": im} for im in images]
        content.append({"type": "text", "text": PROMPT.format(q=q["question"])})
        message = processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False,
            add_generation_prompt=True)
        inputs = processor(text=message, images=images, return_tensors="pt").to(model.device)
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        raw = processor.tokenizer.decode(generated[0][inputs["input_ids"].shape[1]:],
                                         skip_special_tokens=True)
        values, column = parse_values(raw)
        op = row.get("op") or ("sum" if row["family"] == "sum" else "max_minus_second")
        value = execute(op, values)
        out.append({"qid": row["qid"], "family": row["family"], "doc": q["doc_id"],
                    "gold": row["answer"], "value": value, "op": op,
                    "column": column, "n_values": len(values), "raw": raw[:300]})
        print(f"{i+1}/{len(rows)} {row['family']} {row['qid']} n={len(values)} "
              f"-> {value} gold {row['answer']}", flush=True)

    def correct(value, gold):
        try:
            return value is not None and abs(float(value) - float(
                str(gold).replace(",", ""))) <= max(1e-6, 1e-4 * abs(float(gold)))
        except Exception:
            return False

    summary = {}
    for family in ("order", "sum"):
        subset = [r for r in out if r["family"] == family]
        summary[family] = {
            "n": len(subset),
            "listed_values": sum(1 for r in subset if r["n_values"] > 0),
            "correct": sum(1 for r in subset if correct(r["value"], r["gold"])),
        }
        summary[family]["accuracy"] = round(
            summary[family]["correct"] / len(subset), 4) if subset else None
    (OUT / f"{args.out}.json").write_text(json.dumps(out, indent=1) + "\n")
    (OUT / f"{args.out}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), "elapsed", round(time.time() - started, 1))


if __name__ == "__main__":
    main()