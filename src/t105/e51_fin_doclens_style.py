"""T105 E51: DocLens-style baseline on the 25 financial 10-K questions.

The compiler is 24/25 on the T104 financial set. A fair competitive baseline is the
DocLens recipe—page navigation, multi-candidate answer sampling, adjudication—with the same
strong reader and the same evidence pages. This experiment runs:

  sampler: 4 samples at temperature 0.7 with a step-by-step prompt on the compiler's
           statement pages (the baseline is given the pages, so navigation is not the
           confound);
  adjudicator: a temperature-0 call choosing among the candidates;
  vote: the first sample, for a no-adjudication control.

The adjudicated answers are written for the standing gpt-6-luna judge and compared with the
compiler's 24/25 and the single-sample 8B reader.

Outputs: e51_fin_doclens_style.json, e51_fin_doclens_style_toeval.jsonl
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

sys.path.insert(0, ".")
from src.t105.e40_fin_scale import run_case  # noqa: E402

OUT = Path("research/results/T105")
ROOT = Path("research/results/T104")
PAGES = Path("/home/yzx/doct/artifacts/pagecache/dpi150")
SAMPLES = "/DataDisk2/yzx/doct/artifacts/data/MMLongBench/samples.json"
DEFAULT_MODEL = "/home/yzx/doct/artifacts/models/Qwen3-VL-8B-Instruct"
SAMPLER = """You are reading {k} pages of a 10-K annual report. They are the only pages you have.
Question: {q}
Expected answer format: {fmt}
Answer using only these pages. Do not explain. Return only JSON:
{{"answer": <answer>}}"""
ADJ = """Question: {q}
Expected answer format: {fmt}
Candidate answers from independent reads:
{candidates}
Choose the most reliable candidate, correcting it only if the evidence clearly requires it.
Return only JSON: {{"answer": <answer>}}"""


def parse(raw):
    match = re.search(r"\{.*\}", raw, re.S)
    if match:
        try:
            value = json.loads(match.group(0)).get("answer")
            if value is not None:
                return value
        except Exception:
            pass
    return raw.strip()[:160]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--max-width", type=int, default=900)
    parser.add_argument("--load-bits", type=int, default=8)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--out", type=str, default="e51_fin_doclens_style")
    args = parser.parse_args()
    questions = []
    for name in ("fin_auto_dev.json", "fin_holdout.json"):
        questions.extend(json.load(open(ROOT / name)))
    samples = json.load(open(SAMPLES))

    def meta(doc, question):
        for s in samples:
            if s["doc_id"] != doc:
                continue
            if s["question"].strip()[:80] == question.strip()[:80]:
                return s
        return {}

    kwargs = {"torch_dtype": torch.bfloat16, "device_map": args.device}
    if args.load_bits == 8:
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif args.load_bits == 4:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForImageTextToText.from_pretrained(args.model, **kwargs)
    processor = AutoProcessor.from_pretrained(args.model)

    def run(pages, prompt, do_sample, temperature=0.7):
        stem = None
        images = []
        for doc, p in pages:
            stem = doc[:-4] if doc.lower().endswith(".pdf") else doc
            image = Image.open(PAGES / stem / f"page_{p:04d}.png").convert("RGB")
            if image.width > args.max_width:
                image = image.resize((args.max_width,
                                      int(image.height * args.max_width / image.width)))
            images.append(image)
        content = [{"type": "image", "image": im} for im in images]
        content.append({"type": "text", "text": prompt})
        message = processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False,
            add_generation_prompt=True)
        inputs = processor(text=message, images=images, return_tensors="pt").to(model.device)
        gen_kwargs = {"max_new_tokens": args.max_new_tokens, "do_sample": do_sample}
        if do_sample:
            gen_kwargs["temperature"] = temperature
        with torch.no_grad():
            generated = model.generate(**inputs, **gen_kwargs)
        return parse(processor.tokenizer.decode(
            generated[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))

    out, toeval = [], []
    started = time.time()
    for i, item in enumerate(questions):
        doc, q = item["doc_id"], item["question"]
        _, status, detail = run_case(doc, q)
        page_nums = sorted({v.get("page") for v in detail.values() if v.get("page")})
        if not page_nums:
            out.append({**item, "error": "no_pages"})
            continue
        meta_row = meta(doc, q)
        fmt = meta_row.get("answer_format", "number")
        prompt = SAMPLER.format(k=len(page_nums), q=q, fmt=fmt)
        candidates = [run([(doc, p) for p in page_nums], prompt, True)
                      for _ in range(args.samples)]
        adj_prompt = ADJ.format(q=q, fmt=fmt, candidates=json.dumps(candidates, ensure_ascii=False))
        adjudicated = run([(doc, p) for p in page_nums], adj_prompt, False)
        out.append({**item, "pages": page_nums, "candidates": candidates,
                    "first": candidates[0], "adjudicated": adjudicated})
        toeval.append({"doc_id": doc, "question": q,
                       "final_answer": json.dumps({"answer": adjudicated}),
                       "evidence_pages": page_nums})
        print(f"{i+1}/{len(questions)} {doc} pages={page_nums} cand={candidates} "
              f"adj={adjudicated}", flush=True)
    with open(OUT / f"{args.out}_toeval.jsonl", "w") as stream:
        for row in toeval:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    (OUT / f"{args.out}.json").write_text(json.dumps(out, indent=1) + "\n")
    print("elapsed", round(time.time() - started, 1))


if __name__ == "__main__":
    main()