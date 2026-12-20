"""T105 E21: schema-guided VLM extraction + deterministic execution on QA images.

The PubTables-QA annotations and page images are internally consistent, but the PMC OA
PDFs used by T104 are a different pagination/version. This pipeline uses the QA page images
(`images/{doc}/page_{i}.jpg`) and the question's schema:

  1. the VLM extracts the two named values from the images (no arithmetic);
  2. the operation (difference/ratio/compare) is executed programmatically.

This is AIRA's support-local instantiation: the reader supplies values, the program supplies
the answer. It avoids the arithmetic errors seen when the VLM is asked for the final number.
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

ROOT = Path("research/results/T104")
OUT = Path("research/results/T105")
IMG = Path("/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/images")
MODEL = "/home/yzx/doct/artifacts/models/Qwen2.5-VL-3B-Instruct"
PROMPT = """These images are pages from a table. Question:
{q}

Extract the two values the question asks about, in the order the question mentions them.
Do not compute anything. Return only JSON:
{{"first_value": <number or null>, "second_value": <number or null>}}"""


ANNOTATIONS = {}
for _line in open("/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/metadata/annotations.jsonl"):
    _row = json.loads(_line)
    ANNOTATIONS[_row["qid"]] = _row["annotation"].get("table_bbox") or []


def crop_table(image, qid, page_index, pad=20):
    boxes = [b["bbox"] for b in ANNOTATIONS.get(qid, [])
             if b.get("page_index") == page_index and b.get("bbox")]
    if not boxes:
        return image
    x0 = min(b[0] for b in boxes) - pad
    y0 = min(b[1] for b in boxes) - pad
    x1 = max(b[2] for b in boxes) + pad
    y1 = max(b[3] for b in boxes) + pad
    return image.crop((max(0, x0), max(0, y0), min(image.width, x1), min(image.height, y1)))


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


def numbers(text):
    values = []
    for match in re.finditer(r"-?\d+(?:\.\d+)?", str(text)):
        try:
            values.append(float(match.group(0)))
        except Exception:
            pass
    return values


def parse_values(raw):
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        return None, None
    try:
        data = json.loads(match.group(0))
    except Exception:
        return None, None
    def num(value):
        try:
            return float(str(value).replace(",", "").strip())
        except Exception:
            return None
    return num(data.get("first_value")), num(data.get("second_value"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--crop-table", action="store_true")
    parser.add_argument("--model", type=str, default=MODEL)
    parser.add_argument("--max-width", type=int, default=0)
    parser.add_argument("--out", type=str, default="e21_vlm_images")
    args = parser.parse_args()
    rows = json.load(open(ROOT / "pubtables_cell_full.json"))
    if args.limit:
        rows = rows[: args.limit]
    qmap = {json.loads(line)["qid"]: json.loads(line)
            for line in open("/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/data/test.jsonl")}
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda:2")
    processor = AutoProcessor.from_pretrained(args.model)
    out = []
    started = time.time()
    for i, row in enumerate(rows):
        q = qmap.get(row["qid"])
        if not q:
            continue
        paths = image_paths(q)
        if not paths:
            out.append({"qid": row["qid"], "gold": row["answer"], "value": None,
                        "error": "no_images"})
            continue
        images = []
        for path in paths:
            image = Image.open(path).convert("RGB")
            if args.crop_table:
                page_index = int(re.search(r"page_(\d+)$", path.stem).group(1))
                image = crop_table(image, row["qid"], page_index)
            if args.max_width and image.width > args.max_width:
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
            generated = model.generate(**inputs, max_new_tokens=80, do_sample=False)
        raw = processor.tokenizer.decode(generated[0][inputs["input_ids"].shape[1]:],
                                         skip_special_tokens=True)
        first, second = parse_values(raw)
        op = (row.get("schema") or {}).get("op") or "diff"
        value = None
        if first is not None and second is not None:
            if op == "ratio":
                value = first / second if second else None
            else:
                value = abs(first - second)
        out.append({"qid": row["qid"], "gold": row["answer"], "first": first,
                    "second": second, "value": value, "raw": raw[:300],
                    "images": [p.name for p in paths]})
        print(f"{i+1}/{len(rows)} {row['qid']} {first},{second}->{value} gold {row['answer']}",
              flush=True)

    def correct(value, gold):
        try:
            return value is not None and abs(float(value) - float(
                str(gold).replace(",", ""))) <= max(1e-6, 1e-4 * abs(float(gold)))
        except Exception:
            return False

    summary = {
        "n": len(out),
        "extracted": sum(1 for r in out if r.get("first") is not None
                         and r.get("second") is not None),
        "correct": sum(1 for r in out if correct(r.get("value"), r.get("gold"))),
    }
    summary["accuracy"] = round(summary["correct"] / summary["n"], 4) if summary["n"] else None
    (OUT / f"{args.out}.json").write_text(json.dumps(out, indent=1))
    (OUT / f"{args.out}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), "elapsed", round(time.time() - started, 1))


if __name__ == "__main__":
    main()