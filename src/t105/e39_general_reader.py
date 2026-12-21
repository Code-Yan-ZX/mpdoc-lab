"""T105 E39: a fair general-reader baseline on the three natural table families.

The regime-specific arms in E21/E29/E30 use a schema (extract two named values) or a
parser (select the column, execute the operation). A reviewer can object that the reader
was never given the same chance. This experiment runs **the same Qwen2.5-VL-3B, the same
page images, and a general answer prompt** on all three families:

  row-cell (46)   difference / ratio of two named cells
  order (30)      max−second, max/second, max−min
  sum (40)        sum of the named column

No schema, no parser, no programmatic execution: the model must find the evidence and do
the arithmetic itself. This is the "read everything and answer" policy; the regime-aware
arms must beat it at matched model and evidence.

Outputs: research/results/T105/e39_general_reader.json
         research/results/T105/e39_general_reader_summary.json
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
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

sys.path.insert(0, ".")
from src.t105.e21_vlm_images import IMG  # noqa: E402

ROOT = Path("research/results/T104")
OUT = Path("research/results/T105")
DEFAULT_MODEL = "/home/yzx/doct/artifacts/models/Qwen2.5-VL-3B-Instruct"
PROMPT = """These images are pages from a document. Question:
{q}

Answer the question using only these images. Do the arithmetic if needed. Return only JSON:
{{"answer": <number or null>}}"""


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


def parse_answer(raw):
    match = re.search(r"\{.*\}", raw, re.S)
    if match:
        try:
            data = json.loads(match.group(0))
            value = data.get("answer")
            if value is not None:
                try:
                    return float(str(value).replace(",", "").strip())
                except Exception:
                    pass
        except Exception:
            pass
    nums = re.findall(r"-?\d+(?:\.\d+)?", str(raw))
    return float(nums[0]) if nums else None


def load_family(name):
    if name == "rowcell":
        rows = json.load(open(ROOT / "pubtables_cell_full.json"))
    elif name == "order":
        rows = json.load(open(ROOT / "pubtables_extremes.json"))
    elif name == "sum":
        rows = json.load(open(ROOT / "pubtables_sum_policy40.json"))
    else:
        raise ValueError(name)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--families", type=str, default="rowcell,order,sum")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--max-width", type=int, default=900)
    parser.add_argument("--load-bits", type=int, default=0,
                        help="0 = bf16, 8 = int8, 4 = int4")
    parser.add_argument("--out", type=str, default="e39_general_reader")
    args = parser.parse_args()
    families = [f for f in args.families.split(",") if f]
    rows = []
    for family in families:
        for row in load_family(family):
            rows.append({**row, "family": family})
    if args.limit:
        rows = rows[: args.limit]
    qmap = {json.loads(line)["qid"]: json.loads(line)
            for line in open("/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/data/test.jsonl")}
    kwargs = {"torch_dtype": torch.bfloat16, "device_map": args.device}
    if args.load_bits == 8:
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif args.load_bits == 4:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForImageTextToText.from_pretrained(args.model, **kwargs)
    processor = AutoProcessor.from_pretrained(args.model)
    out = []
    started = time.time()
    for i, row in enumerate(rows):
        q = qmap.get(row["qid"])
        if not q:
            continue
        paths = image_paths(q)
        if not paths:
            out.append({"qid": row["qid"], "family": row["family"],
                        "gold": row["answer"], "value": None, "error": "no_images"})
            continue
        images = []
        for path in paths:
            image = Image.open(path).convert("RGB")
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
            generated = model.generate(**inputs, max_new_tokens=64, do_sample=False)
        raw = processor.tokenizer.decode(generated[0][inputs["input_ids"].shape[1]:],
                                         skip_special_tokens=True)
        value = parse_answer(raw)
        out.append({"qid": row["qid"], "family": row["family"], "doc": q["doc_id"],
                    "gold": row["answer"], "value": value, "raw": raw[:300],
                    "n_images": len(images)})
        print(f"{i+1}/{len(rows)} {row['family']} {row['qid']} -> {value} "
              f"gold {row['answer']}", flush=True)

    def correct(value, gold):
        try:
            return value is not None and abs(float(value) - float(
                str(gold).replace(",", ""))) <= max(1e-6, 1e-4 * abs(float(gold)))
        except Exception:
            return False

    summary = {}
    for family in families:
        subset = [r for r in out if r["family"] == family]
        summary[family] = {
            "n": len(subset),
            "answered": sum(1 for r in subset if r.get("value") is not None),
            "correct": sum(1 for r in subset if correct(r.get("value"), r.get("gold"))),
        }
        summary[family]["accuracy"] = round(
            summary[family]["correct"] / len(subset), 4) if subset else None
    (OUT / f"{args.out}.json").write_text(json.dumps(out, indent=1) + "\n")
    (OUT / f"{args.out}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), "elapsed", round(time.time() - started, 1))


if __name__ == "__main__":
    main()