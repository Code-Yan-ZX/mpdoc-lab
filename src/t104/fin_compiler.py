"""LLM obligation compiler: question -> {formula, operands} -> locate/extract/compute.

Replaces the hand-written formula library with a model-generated obligation program.
The executor is generic: it maps statement names to titles, locates the page, parses the
named line item for the requested fiscal-year offset, and evaluates the formula.
"""
import json
import re
import sys
from pathlib import Path

import torch

ROOT = Path("research/results/T104")
MODEL = "/home/yzx/doct/artifacts/models/Qwen3.5-9B"
TITLES = {
    "income": ["CONSOLIDATED STATEMENTS OF INCOME", "CONSOLIDATED STATEMENTS OF OPERATIONS",
               "Consolidated Statements of Earnings"],
    "balance": ["CONSOLIDATED BALANCE SHEETS", "Consolidated Balance Sheets"],
    "cashflow": ["CONSOLIDATED STATEMENTS OF CASH FLOWS", "Consolidated Statements of Cash Flows"],
}
PROMPT = """You are compiling a financial question into an evidence-acquisition program.
The document is a 10-K annual report. Question: {q}

Return only JSON:
{{"formula": "<python arithmetic expression over operand names>",
  "operands": [{{"name": "<short name>", "statement": "income|balance|cashflow",
                 "label": "<exact line-item label as printed in that statement>",
                 "year_offset": 0}}]}}

Rules:
- Use year_offset 0 for the fiscal year named in the question, -1 for the prior year.
- For an average of current and prior use two operands and (a + b)/2.
- Labels must be exact statement line items (e.g. "Cost of sales", "Total current liabilities").
- Ratios are fractions (not percentages) unless the question asks for a percentage.
- Do not include explanations."""

sys.path.insert(0, ".")
from src.t104.fin_statements import block_numbers, locate, year_order


def parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def main():
    rows = json.load(open(ROOT / "fin_statements.json"))
    out_path = ROOT / "fin_compiler.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(l)["doc_id"] + "|" + json.loads(l)["question"] for l in out_path.open()}
    from transformers import AutoModelForImageTextToText, AutoProcessor
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map="cuda:0")
    proc = AutoProcessor.from_pretrained(MODEL)
    with out_path.open("a") as f:
        for r in rows:
            key = r["doc_id"] + "|" + r["question"]
            if key in done:
                continue
            msgs = [{"role": "user", "content": [{"type": "text", "text": PROMPT.format(q=r["question"])}]}]
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)
            inp = proc(text=text, return_tensors="pt").to("cuda:0")
            with torch.no_grad():
                o = model.generate(**inp, max_new_tokens=260, do_sample=False)
            raw = proc.tokenizer.decode(o[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
            f.write(json.dumps({"doc_id": r["doc_id"], "question": r["question"],
                                "raw": raw, "schema": parse(raw)}, ensure_ascii=False) + "\n")
            f.flush()
            print(r["kind"], parse(raw) is not None, flush=True)


if __name__ == "__main__":
    main()