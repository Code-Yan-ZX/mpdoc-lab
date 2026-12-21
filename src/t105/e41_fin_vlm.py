"""T105 E41: matched-evidence comparison — obligation compiler vs general VLM reader.

E40 answers 49 of the 83 MMLongBench 10-K questions with the obligation compiler. A
reviewer can ask whether the gain is from *reading different pages* (acquisition) or from
the *obligation schema* (grounding + programmatic composition). This experiment removes
the acquisition difference: the VLM sees exactly the statement pages the compiler used,
with the same question and a general answer prompt.

If the compiler still wins on the same pages, the schema/grounding is the lever. If the VLM
matches it, the compiler's advantage was page selection.

Outputs: research/results/T105/e41_fin_vlm.json
         research/results/T105/e41_fin_vlm_summary.json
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
from src.t105.e40_fin_scale import agrees, run_case  # noqa: E402

OUT = Path("research/results/T105")
PAGES = Path("/home/yzx/doct/artifacts/pagecache/dpi150")
DEFAULT_MODEL = "/home/yzx/doct/artifacts/models/Qwen2.5-VL-3B-Instruct"
PROMPT = """These images are pages from a 10-K annual report. Question:
{q}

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
    parser.add_argument("--max-width", type=int, default=900)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--load-bits", type=int, default=0)
    parser.add_argument("--out", type=str, default="e41_fin_vlm")
    args = parser.parse_args()
    rows = json.load(open(OUT / "e40_fin_scale.json"))["rows"]
    rows = [r for r in rows if r["status"] == "ok"]
    if args.limit:
        rows = rows[: args.limit]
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
        doc = row["doc"]
        _, status, detail = run_case(doc, row["question"])
        pages = sorted({v.get("page") for v in detail.values() if v.get("page")})
        stem = doc[:-4] if doc.lower().endswith(".pdf") else doc
        paths = [PAGES / stem / f"page_{p:04d}.png" for p in pages]
        paths = [p for p in paths if p.exists()][:3]
        if not paths:
            out.append({**row, "vlm_value": None, "vlm_agree": None,
                        "error": "no_pages", "pages": pages})
            continue
        images = []
        for path in paths:
            image = Image.open(path).convert("RGB")
            if image.width > args.max_width:
                image = image.resize((args.max_width,
                                      int(image.height * args.max_width / image.width)))
            images.append(image)
        content = [{"type": "image", "image": im} for im in images]
        content.append({"type": "text", "text": PROMPT.format(q=row["question"])})
        message = processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False,
            add_generation_prompt=True)
        inputs = processor(text=message, images=images, return_tensors="pt").to(model.device)
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=64, do_sample=False)
        raw = processor.tokenizer.decode(generated[0][inputs["input_ids"].shape[1]:],
                                         skip_special_tokens=True)
        value = parse_answer(raw)
        out.append({**row, "vlm_value": value, "vlm_raw": raw[:300],
                    "vlm_agree": agrees(value, row["gold"], row["question"], detail, doc)
                    if value is not None else None,
                    "vlm_close": agrees(value, row["gold"], row["question"], detail, doc,
                                        tolerance=4.0) if value is not None else None,
                    "pages": pages, "n_images": len(images)})
        print(f"{i+1}/{len(rows)} {doc} pages={pages} vlm={value} gold={row['gold']} "
              f"compiler={row['value']}", flush=True)

    summary = {
        "n": len(out),
        "compiler_correct": sum(bool(r.get("agree")) for r in out),
        "vlm_answered": sum(1 for r in out if r.get("vlm_value") is not None),
        "vlm_correct": sum(bool(r.get("vlm_agree")) for r in out),
        "vlm_close": sum(bool(r.get("vlm_close")) for r in out),
        "compiler_accuracy": round(sum(bool(r.get("agree")) for r in out) / len(out), 4)
        if out else None,
        "vlm_accuracy": round(sum(bool(r.get("vlm_agree")) for r in out) / len(out), 4)
        if out else None,
    }
    (OUT / f"{args.out}.json").write_text(json.dumps(out, indent=1) + "\n")
    (OUT / f"{args.out}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), "elapsed", round(time.time() - started, 1))


if __name__ == "__main__":
    main()