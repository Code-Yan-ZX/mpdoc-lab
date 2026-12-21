"""T105 E64: Qwen3.5-9B text baseline on the 25 financial questions.

DocLens uses Qwen3.5-9B. The compiler has only been compared to 3B/8B readers. This
experiment runs the **same 9B backbone** as a text reader on the compiler's statement pages,
with thinking disabled, and judges the answers with the standing evaluator.

If 9B is still far below the compiler, the typed gain is not a model-scale artifact.

Outputs: e64_9b_text_fin.json, e64_9b_text_fin_toeval.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch
from transformers import (
    AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig,
)

sys.path.insert(0, ".")
from src.t104.fin_statements import TEXT  # noqa: E402
from src.t105.e40_fin_scale import run_case  # noqa: E402

OUT = Path("research/results/T105")
ROOT = Path("research/results/T104")
DEFAULT_MODEL = "/home/yzx/doct/artifacts/models/Qwen3.5-9B"
PROMPT = """The following are pages from a 10-K annual report.

{pages}

Question: {q}

Answer using only these pages. Do not explain. Return only JSON:
{{"answer": <number or null>}}"""


def parse(raw):
    match = re.search(r"\{.*\}", raw, re.S)
    if match:
        try:
            value = json.loads(match.group(0)).get("answer")
            if value is not None:
                return value
        except Exception:
            pass
    nums = re.findall(r"-?\d+(?:\.\d+)?", str(raw))
    return float(nums[-1]) if nums else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--load-bits", type=int, default=8)
    parser.add_argument("--max-chars", type=int, default=12000)
    parser.add_argument("--out", type=str, default="e64_9b_text_fin")
    args = parser.parse_args()
    questions = []
    for name in ("fin_auto_dev.json", "fin_holdout.json"):
        questions.extend(json.load(open(ROOT / name)))
    kwargs = {"torch_dtype": torch.bfloat16, "device_map": args.device}
    if args.load_bits == 8:
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    model = AutoModelForImageTextToText.from_pretrained(args.model, **kwargs)
    processor = AutoProcessor.from_pretrained(args.model)
    out, toeval = [], []
    started = time.time()
    for i, item in enumerate(questions):
        doc, q = item["doc_id"], item["question"]
        _, status, detail = run_case(doc, q)
        pages = sorted({v.get("page") for v in detail.values() if v.get("page")})
        text = "\n\n".join(f"[page {p}]\n{TEXT[doc][p]}" for p in pages)[: args.max_chars]
        prompt = PROMPT.format(pages=text, q=q)
        message = processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = processor(text=message, return_tensors="pt").to(model.device)
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=64, do_sample=False)
        raw = processor.tokenizer.decode(generated[0][inputs["input_ids"].shape[1]:],
                                         skip_special_tokens=True)
        value = parse(raw)
        out.append({**item, "pages": pages, "value": value, "raw": raw[:200]})
        toeval.append({"doc_id": doc, "question": q,
                       "final_answer": json.dumps({"answer": value}),
                       "evidence_pages": pages})
        print(f"{i+1}/{len(questions)} {doc} value={value}", flush=True)
    with open(OUT / f"{args.out}_toeval.jsonl", "w") as stream:
        for row in toeval:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    (OUT / f"{args.out}.json").write_text(json.dumps(out, indent=1) + "\n")
    print("elapsed", round(time.time() - started, 1))


if __name__ == "__main__":
    main()