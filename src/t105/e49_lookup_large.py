"""T105 E49: larger semantic page-influence sample (lookup, 2–3 gold pages).

E48's 12-question pilot gave a directional signal (gold drops 2/5 on base-correct vs
non-gold adds 0/8) but was too small. This experiment uses **all 21 lookup questions with
2–3 gold pages** plus 9 one-page lookups from T104's phase1 dev/confirm sample, and writes
the base answers for gpt-6-luna judging.

Conditions: base (gold pages), drop each gold page (2–3-page questions), add one nearby
non-gold page. Outputs: e49_lookup_large.json, e49_toeval.jsonl.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import (
    AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig,
)

OUT = Path("research/results/T105")
ROOT = Path("research/results/T104")
PAGES = Path("/home/yzx/doct/artifacts/pagecache/dpi150")
DEFAULT_MODEL = "/home/yzx/doct/artifacts/models/Qwen3-VL-8B-Instruct"
JSONP = """You are reading {k} pages of a long document. They are the only pages you have.
Question: {q}
Expected answer format: {fmt}
Answer using only these pages.
Return only JSON: {{"answer": <answer in the expected format>}}"""


def norm(text):
    return re.sub(r"\s+", " ", str(text or "").lower()).strip()


def parse(raw):
    match = re.search(r"\{.*\}", raw, re.S)
    if match:
        try:
            return json.loads(match.group(0)).get("answer")
        except Exception:
            pass
    return raw.strip()[:120]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--max-width", type=int, default=900)
    parser.add_argument("--load-bits", type=int, default=8)
    parser.add_argument("--one-page", type=int, default=9)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="e49_lookup_large")
    args = parser.parse_args()
    sample = [json.loads(line) for line in open(ROOT / "phase1_sample.jsonl")]
    ref = {(r["doc_id"], r["question"]): r
           for r in map(json.loads, open(ROOT / "phase1_reference.jsonl"))}
    multi = [r for r in sample if r["task"] == "lookup" and 2 <= len(r["gold"]) <= 3]
    one = [r for r in sample if r["task"] == "lookup" and len(r["gold"]) == 1]
    rng = random.Random(args.seed)
    rng.shuffle(one)
    selected = multi + one[: args.one_page]
    kwargs = {"torch_dtype": torch.bfloat16, "device_map": args.device}
    if args.load_bits == 8:
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif args.load_bits == 4:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForImageTextToText.from_pretrained(args.model, **kwargs)
    processor = AutoProcessor.from_pretrained(args.model)

    def run(doc, pages, question, fmt):
        stem = doc[:-4] if doc.lower().endswith(".pdf") else doc
        images = []
        for p in pages:
            image = Image.open(PAGES / stem / f"page_{p:04d}.png").convert("RGB")
            if image.width > args.max_width:
                image = image.resize((args.max_width,
                                      int(image.height * args.max_width / image.width)))
            images.append(image)
        content = [{"type": "image", "image": im} for im in images]
        content.append({"type": "text", "text": JSONP.format(
            k=len(images), q=question, fmt=fmt)})
        message = processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False,
            add_generation_prompt=True)
        inputs = processor(text=message, images=images, return_tensors="pt").to(model.device)
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=80, do_sample=False)
        raw = processor.tokenizer.decode(generated[0][inputs["input_ids"].shape[1]:],
                                         skip_special_tokens=True)
        return parse(raw)

    out, toeval = [], []
    started = time.time()
    for i, row in enumerate(selected):
        key = (row["doc_id"], row["question"])
        meta = ref.get(key, {})
        fmt = meta.get("fmt", row.get("fmt", "Str"))
        gold_pages = list(row["gold"])
        stem = row["doc_id"][:-4] if row["doc_id"].lower().endswith(".pdf") else row["doc_id"]
        all_pages = sorted(int(p.stem.split("_")[1]) for p in (PAGES / stem).glob("page_*.png"))
        non_gold = [p for p in all_pages if p not in gold_pages]
        near = [p for p in non_gold if any(abs(p - g) <= 2 for g in gold_pages)]
        distractor = rng.choice(near) if near else (rng.choice(non_gold) if non_gold else None)
        conditions = {"base": gold_pages}
        for j, page in enumerate(gold_pages):
            if len(gold_pages) > 1:
                conditions[f"drop_{j+1}"] = [p for p in gold_pages if p != page]
        if distractor is not None:
            conditions["add_distractor"] = gold_pages + [distractor]
        answers = {}
        for name, pages in conditions.items():
            answers[name] = {"pages": pages,
                             "answer": run(row["doc_id"], pages, row["question"], fmt)}
        base = answers["base"]["answer"]
        toeval.append({"doc_id": row["doc_id"], "question": row["question"],
                       "final_answer": json.dumps({"answer": base}),
                       "evidence_pages": gold_pages})
        out.append({"doc": row["doc_id"], "question": row["question"],
                    "gold_pages": gold_pages, "fmt": fmt, "base_answer": base,
                    "conditions": answers,
                    "drop_changes": [n for n in answers if n.startswith("drop_")
                                     and norm(str(answers[n]["answer"])) != norm(str(base))],
                    "add_changes": ("add_distractor" in answers
                                    and norm(str(answers["add_distractor"]["answer"]))
                                    != norm(str(base)))})
        print(f"{i+1}/{len(selected)} {row['doc_id']} drops={out[-1]['drop_changes']} "
              f"add={out[-1]['add_changes']}", flush=True)
    summary = {
        "n": len(out),
        "drop_opportunities": sum(len(r["gold_pages"]) for r in out
                                  if len(r["gold_pages"]) > 1),
        "drop_changes": sum(len(r["drop_changes"]) for r in out),
        "add_opportunities": sum(1 for r in out if "add_distractor" in r["conditions"]),
        "add_changes": sum(1 for r in out if r["add_changes"]),
    }
    (OUT / f"{args.out}.json").write_text(json.dumps({"summary": summary, "rows": out},
                                                     indent=1) + "\n")
    with open(OUT / f"{args.out}_toeval.jsonl", "w") as stream:
        for row in toeval:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    (OUT / f"{args.out}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), "elapsed", round(time.time() - started, 1))


if __name__ == "__main__":
    main()