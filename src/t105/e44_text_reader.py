"""T105 E44: text-modality baseline on the compiler's own evidence pages.

E41 gave the VLM the compiler's page *images* and it answered 7/49. A reviewer can object
that the compiler also has the native text layer, so the gain is modality, not composition.
This experiment gives the same Qwen2.5-VL-3B the **text layer of the same pages** and the
same general question. If the text reader is still far below the compiler, the lever is the
typed obligation and programmatic composition, not access to text.

Outputs: research/results/T105/e44_text_reader.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, ".")
from src.t104.fin_statements import TEXT  # noqa: E402
from src.t105.e40_fin_scale import agrees, run_case  # noqa: E402

OUT = Path("research/results/T105")
DEFAULT_MODEL = "/home/yzx/doct/artifacts/models/Qwen2.5-VL-3B-Instruct"
PROMPT = """The following are pages from a 10-K annual report.

{pages}

Question: {q}

Answer the question using only these pages. Do the arithmetic if needed. Return only JSON:
{{"answer": <number or null>}}"""


def parse_answer(raw):
    match = re.search(r"\{.*\}", raw, re.S)
    if match:
        try:
            value = json.loads(match.group(0)).get("answer")
            if value is not None:
                try:
                    return float(str(value).replace(",", "").replace("$", "").strip("%"))
                except Exception:
                    pass
        except Exception:
            pass
    nums = re.findall(r"-?\d+(?:\.\d+)?", str(raw))
    return float(nums[0]) if nums else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--max-chars", type=int, default=12000)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", type=str, default="e44_text_reader")
    args = parser.parse_args()
    rows = json.load(open(OUT / "e40_fin_scale.json"))["rows"]
    rows = [r for r in rows if r["status"] == "ok"]
    if args.limit:
        rows = rows[: args.limit]
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map=args.device)
    processor = AutoProcessor.from_pretrained(args.model)
    out = []
    started = time.time()
    for i, row in enumerate(rows):
        doc = row["doc"]
        _, status, detail = run_case(doc, row["question"])
        pages = sorted({v.get("page") for v in detail.values() if v.get("page")})
        text = "\n\n".join(f"[page {p}]\n{TEXT[doc][p]}" for p in pages)[: args.max_chars]
        prompt = PROMPT.format(pages=text, q=row["question"])
        message = processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
            tokenize=False, add_generation_prompt=True)
        inputs = processor(text=message, return_tensors="pt").to(model.device)
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=64, do_sample=False)
        raw = processor.tokenizer.decode(generated[0][inputs["input_ids"].shape[1]:],
                                         skip_special_tokens=True)
        value = parse_answer(raw)
        out.append({**row, "text_value": value, "text_raw": raw[:300], "pages": pages,
                    "text_agree": agrees(value, row["gold"], row["question"], detail, doc)
                    if value is not None else None})
        print(f"{i+1}/{len(rows)} {doc} pages={pages} text={value} gold={row['gold']} "
              f"compiler={row['value']}", flush=True)
    summary = {
        "n": len(out),
        "compiler_correct": sum(bool(r.get("agree")) for r in out),
        "text_answered": sum(1 for r in out if r.get("text_value") is not None),
        "text_correct": sum(bool(r.get("text_agree")) for r in out),
    }
    summary["compiler_accuracy"] = round(
        summary["compiler_correct"] / len(out), 4) if out else None
    summary["text_accuracy"] = round(summary["text_correct"] / len(out), 4) if out else None
    (OUT / f"{args.out}.json").write_text(json.dumps(out, indent=1) + "\n")
    (OUT / f"{args.out}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), "elapsed", round(time.time() - started, 1))


if __name__ == "__main__":
    main()