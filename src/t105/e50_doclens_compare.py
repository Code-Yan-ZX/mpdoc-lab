"""T105 E50: head-to-head with DocLens on its 160 formal dev questions.

T049 ran an adapted DocLens (Qwen3.5-9B, gpt-6-luna judge) on 160 MMLongBench-Doc dev
questions: 112/160 correct (70.0%). This experiment runs our general decision policy on
**exactly those questions** with ColPali top-k pages and Qwen3-VL-8B (8-bit):

  view A: top-2 pages
  view B: top-4 pages
  answer: view A at full coverage; accept when A and B agree (sufficiency gate).

Answers are written to a judge file for the standing gpt-6-luna evaluator; the comparison
is on the same questions, same judge, different reader/backbone and budget. The typed
financial/table arms are separate because DocLens was not run on those tasks.

Outputs: research/results/T105/e50_doclens_compare.json,
         research/results/T105/e50_doclens_toeval.jsonl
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
from transformers import (
    AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig,
)

OUT = Path("research/results/T105")
PAGES = Path("/home/yzx/doct/artifacts/pagecache/dpi150")
TOPPAGES = Path("/home/yzx/doct/artifacts/data/MMLongBench/query_top_pages/top_pages_k30_full.json")
DEFAULT_MODEL = "/home/yzx/doct/artifacts/models/Qwen3-VL-8B-Instruct"
PROMPT = """These images are pages from a document. Question:
{q}

Answer the question using only these images. If the pages do not contain the answer, return
"Not answerable". Return only JSON: {{"answer": "<short answer>"}}"""


def norm(text):
    return re.sub(r"\s+", " ", str(text or "").lower()).strip()


def parse(raw):
    match = re.search(r"\{.*\}", raw, re.S)
    if match:
        try:
            value = json.loads(match.group(0)).get("answer")
            if value is not None:
                return str(value)
        except Exception:
            pass
    return raw.strip()[:120]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--max-width", type=int, default=900)
    parser.add_argument("--load-bits", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", type=str, default="e50_doclens_compare")
    args = parser.parse_args()
    # DocLens formal questions and scores.
    doclens = []
    for line in open("research/results/T049/judgments.jsonl"):
        row = json.loads(line)
        if row["arm"] == "B_doclens" and row["split"] == "formal":
            rj = row.get("raw_judgment") or {}
            doclens.append({"sample_id": row["sample_id"],
                            "doc_id": rj.get("doc_id"),
                            "question": rj.get("question"),
                            "group": row.get("group"),
                            "doclens_score": bool(row.get("score"))})
    if args.limit:
        doclens = doclens[: args.limit]
    entries = json.load(open(TOPPAGES))["entries"]
    by_key = {(e["doc_id"], e["question"]): e["top_pages"] for e in entries.values()}
    kwargs = {"torch_dtype": torch.bfloat16, "device_map": args.device}
    if args.load_bits == 8:
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif args.load_bits == 4:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForImageTextToText.from_pretrained(args.model, **kwargs)
    processor = AutoProcessor.from_pretrained(args.model)

    def run(doc, pages, question):
        stem = doc[:-4] if doc.lower().endswith(".pdf") else doc
        images = []
        for p in pages:
            path = PAGES / stem / f"page_{p:04d}.png"
            if not path.exists():
                continue
            image = Image.open(path).convert("RGB")
            if image.width > args.max_width:
                image = image.resize((args.max_width,
                                      int(image.height * args.max_width / image.width)))
            images.append(image)
        if not images:
            return None, 0
        content = [{"type": "image", "image": im} for im in images]
        content.append({"type": "text", "text": PROMPT.format(q=question)})
        message = processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False,
            add_generation_prompt=True)
        inputs = processor(text=message, images=images, return_tensors="pt").to(model.device)
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=64, do_sample=False)
        raw = processor.tokenizer.decode(generated[0][inputs["input_ids"].shape[1]:],
                                         skip_special_tokens=True)
        return parse(raw), len(images)

    out, toeval = [], []
    started = time.time()
    for i, item in enumerate(doclens):
        top = by_key.get((item["doc_id"], item["question"]))
        if not top:
            out.append({**item, "error": "no_colpali"})
            continue
        a, _ = run(item["doc_id"], top[:2], item["question"])
        b, _ = run(item["doc_id"], top[:4], item["question"])
        agree = norm(a) == norm(b) and a is not None
        out.append({**item, "top_pages": top[:6], "answer_top2": a, "answer_top4": b,
                    "agree": bool(agree)})
        toeval.append({"doc_id": item["doc_id"], "question": item["question"],
                       "final_answer": json.dumps({"answer": a}),
                       "evidence_pages": top[:2]})
        if (i + 1) % 10 == 0:
            print(f"{i+1}/{len(doclens)} elapsed={time.time()-started:.0f}s", flush=True)
    with open(OUT / f"{args.out}_toeval.jsonl", "w") as stream:
        for row in toeval:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "n": len(out),
        "doclens_correct": sum(1 for r in out if r.get("doclens_score")),
        "colpali_matched": sum(1 for r in out if "answer_top2" in r),
        "agreement": sum(1 for r in out if r.get("agree")),
        "by_group": {},
    }
    for group in sorted({r.get("group") for r in out if r.get("group")}):
        subset = [r for r in out if r.get("group") == group]
        summary["by_group"][group] = {
            "n": len(subset),
            "doclens_correct": sum(1 for r in subset if r.get("doclens_score")),
            "agreement": sum(1 for r in subset if r.get("agree")),
        }
    (OUT / f"{args.out}.json").write_text(json.dumps({"summary": summary, "rows": out},
                                                     indent=1) + "\n")
    (OUT / f"{args.out}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), "elapsed", round(time.time() - started, 1))


if __name__ == "__main__":
    main()