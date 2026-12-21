"""T105 E54: closed-list learned template selection on the 25 financial questions.

T104's free-form compiler is 8/21 (38.1%): a 9B model must invent the formula and operands.
This experiment separates template selection from free-form generation: the model is given
the closed list of the hand library's templates (name + formula) and must choose one per
question. Execution is deterministic (the same grounding/executor as E40), so selection
accuracy is the learned-compiler metric.

Gold selection: the template the hand regex matcher chooses (the matcher executes 24/25).
If the model matches it, the learned selector is a viable compiler layer; free-form formula
invention remains the open problem.

Outputs: research/results/T105/e54_template_selector.json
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
from src.t105.e40_fin_scale import ORDERED, run_case  # noqa: E402

OUT = Path("research/results/T105")
ROOT = Path("research/results/T104")
DEFAULT_MODEL = "/home/yzx/doct/artifacts/models/Qwen3-VL-8B-Instruct"
PROMPT = """You are compiling a financial question into a formula. Choose exactly one template
from the list; do not invent a new formula.

Question: {q}

Templates (name: formula):
{templates}

Return only JSON: {{"template": "<name>"}}"""


def gold_template(question):
    q = question.lower()
    for name, pattern, formula, _ in ORDERED:
        if re.search(pattern, q):
            return name
    return None


def parse(raw):
    match = re.search(r"\{.*\}", raw, re.S)
    if match:
        try:
            value = json.loads(match.group(0)).get("template")
            if value:
                return str(value).strip()
        except Exception:
            pass
    # Fallback: first known template name mentioned in the raw text.
    for name, _, _, _ in ORDERED:
        if name in raw:
            return name
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--load-bits", type=int, default=8)
    parser.add_argument("--out", type=str, default="e54_template_selector")
    args = parser.parse_args()
    questions = []
    for name in ("fin_auto_dev.json", "fin_holdout.json"):
        questions.extend(json.load(open(ROOT / name)))
    templates = "\n".join(f"- {name}: {formula}"
                          for name, _, formula, _ in ORDERED)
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
        gold = gold_template(item["question"])
        prompt = PROMPT.format(q=item["question"], templates=templates)
        message = processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
            tokenize=False, add_generation_prompt=True)
        inputs = processor(text=message, return_tensors="pt").to(model.device)
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=64, do_sample=False)
        raw = processor.tokenizer.decode(generated[0][inputs["input_ids"].shape[1]:],
                                         skip_special_tokens=True)
        predicted = parse(raw)
        out.append({"doc": item["doc_id"], "question": item["question"],
                    "gold_template": gold, "predicted_template": predicted,
                    "correct": predicted == gold})
        print(f"{i+1}/{len(questions)} gold={gold} pred={predicted} "
              f"{'OK' if predicted == gold else 'X'}", flush=True)
    n = len(out)
    summary = {
        "n": n,
        "gold_templates": sum(1 for r in out if r["gold_template"]),
        "selection_correct": sum(1 for r in out if r["correct"]),
        "selection_accuracy": round(sum(1 for r in out if r["correct"]) / n, 4)
        if n else None,
        "free_form_reference": {"correct": 8, "n": 21, "accuracy": 0.381},
    }
    (OUT / f"{args.out}.json").write_text(json.dumps({"summary": summary, "rows": out},
                                                     indent=1) + "\n")
    (OUT / f"{args.out}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()