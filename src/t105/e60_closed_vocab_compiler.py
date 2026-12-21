"""T105 E60: closed-vocabulary learned compiler on the 25 financial questions.

T104's free-form compiler (8/21) fails largely on invented line-item labels. This experiment
gives Qwen3-VL-8B (8-bit, text-only) the **closed vocabulary** of the statement pages' own
line items and values, and asks it to choose operands and a Python formula. Execution is
programmatic: the chosen labels are grounded to the page's numbers for the fiscal year.

If this reaches well above 8/21, the compiler gap is label invention, not formula reasoning.
The hand library (24/25) remains the ceiling.

Outputs: research/results/T105/e60_closed_vocab_compiler.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch
from transformers import (
    AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig,
)

sys.path.insert(0, ".")
from src.t104.fin_statements import block_numbers, year_order  # noqa: E402
from src.t104.fin_template import line_items  # noqa: E402
from src.t105.e40_fin_scale import agrees, run_case  # noqa: E402

OUT = Path("research/results/T105")
ROOT = Path("research/results/T104")
DEFAULT_MODEL = "/home/yzx/doct/artifacts/models/Qwen3-VL-8B-Instruct"
PROMPT = """You are a financial analyst. Answer the question using ONLY the line items below.

Question: {q}
Fiscal year: {year}

Statement line items (label: values in year order):
{items}

Choose the exact labels needed and write a Python arithmetic formula over operand names.
Do not invent labels. Return only JSON:
{{"operands": {{"<name>": "<exact label>"}}, "formula": "<python expression over names>"}}"""


def parse(raw):
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--load-bits", type=int, default=8)
    parser.add_argument("--max-labels", type=int, default=60)
    parser.add_argument("--out", type=str, default="e60_closed_vocab_compiler")
    args = parser.parse_args()
    questions = []
    for name in ("fin_auto_dev.json", "fin_holdout.json"):
        questions.extend(json.load(open(ROOT / name)))
    samples = json.load(open("/DataDisk2/yzx/doct/artifacts/data/MMLongBench/samples.json"))
    by_doc = {}
    for s in samples:
        by_doc.setdefault(s["doc_id"], []).append(s)

    def gold_for(doc, question):
        for s in by_doc.get(doc, []):
            if s["question"].strip()[:80] == question.strip()[:80]:
                return s["answer"]
        return None
    kwargs = {"torch_dtype": torch.bfloat16, "device_map": args.device}
    if args.load_bits == 8:
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif args.load_bits == 4:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForImageTextToText.from_pretrained(args.model, **kwargs)
    processor = AutoProcessor.from_pretrained(args.model)
    out = []
    for i, item in enumerate(questions):
        doc, q = item["doc_id"], item["question"]
        gold = gold_for(doc, q)
        year = int(re.search(r"(20\d{2})", q).group(1)) if re.search(r"(20\d{2})", q) else 2021
        _, status, detail = run_case(doc, q)
        pages = sorted({v.get("page") for v in detail.values() if v.get("page")})
        if not pages:
            out.append({**item, "status": "no_pages"})
            continue
        vocab, seen = [], set()
        for page in pages:
            for label in line_items(doc, page):
                key = re.sub(r"\s+", " ", label).strip()
                if key in seen:
                    continue
                nums, _ = block_numbers(doc, page, label)
                if nums:
                    seen.add(key)
                    vocab.append((key, nums[:4], page))
        vocab = vocab[: args.max_labels]
        items = "\n".join(f"- {label}: {nums}" for label, nums, _ in vocab)
        prompt = PROMPT.format(q=q, year=year, items=items)
        message = processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
            tokenize=False, add_generation_prompt=True)
        inputs = processor(text=message, return_tensors="pt").to(model.device)
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        raw = processor.tokenizer.decode(generated[0][inputs["input_ids"].shape[1]:],
                                         skip_special_tokens=True)
        parsed = parse(raw)
        value, exec_status, exec_detail = None, "parse_error", {}
        if parsed and isinstance(parsed.get("operands"), dict) and parsed.get("formula"):
            env = {}
            ok = True
            for name, label in parsed["operands"].items():
                label = str(label)
                page = next((p for l, _, p in vocab if l == label), None)
                if page is None:
                    ok = False
                    exec_status = f"label_not_in_vocab:{name}"
                    break
                nums, _ = block_numbers(doc, page, label)
                idx = year_order(doc, page, year)
                if len(nums) <= idx:
                    ok = False
                    exec_status = f"no_value:{name}"
                    break
                env[name] = nums[idx]
                exec_detail[name] = {"label": label, "page": page, "value": nums[idx]}
            if ok and not re.search(r"[^a-zA-Z0-9_+\-*/(). ]", parsed["formula"]):
                try:
                    value = eval(parsed["formula"], {"__builtins__": {"abs": abs}}, env)
                    exec_status = "ok"
                except Exception as exc:
                    exec_status = f"eval:{type(exc).__name__}"
            elif ok:
                exec_status = "unsafe_formula"
        out.append({**item, "pages": pages, "year": year,
                    "compiler": parsed, "value": value, "status": exec_status,
                    "detail": exec_detail, "raw": raw[:300]})
        print(f"{i+1}/{len(questions)} {doc} status={exec_status} value={value} "
              f"gold={gold}", flush=True)
    n = len(out)
    answered = [r for r in out if r["status"] == "ok"]
    correct = sum(1 for r in answered
                  if agrees(r["value"], gold_for(r["doc_id"], r["question"]), r["question"], r["detail"], r["doc_id"]))
    summary = {
        "n": n,
        "answered": len(answered),
        "correct": correct,
        "accuracy": round(correct / n, 4) if n else None,
        "precision": round(correct / len(answered), 4) if answered else None,
        "hand_library": {"correct": 24, "n": 25, "accuracy": 0.96},
        "free_form_reference": {"correct": 8, "n": 21, "accuracy": 0.381},
    }
    (OUT / f"{args.out}.json").write_text(json.dumps({"summary": summary, "rows": out},
                                                     indent=1) + "\n")
    (OUT / f"{args.out}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()