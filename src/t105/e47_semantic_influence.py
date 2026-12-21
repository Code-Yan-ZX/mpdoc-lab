"""T105 E47: semantic page-level influence on MMLongBench-Doc.

E33 tested support/control cell deletion on table images. This experiment asks the same
question at the page level on general long documents: does removing an annotated gold
evidence page change the reader's answer, and does adding a non-gold page change it?

For 2-gold-page questions: all / drop page 1 / drop page 2 / add one non-gold page.
For 1-gold-page questions: all / add one non-gold page.
Answer change is exact-normalized string mismatch; correctness uses numeric/token
normalization (programmatic, not judge-scored).

Outputs: research/results/T105/e47_semantic_influence.json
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
PAGES = Path("/home/yzx/doct/artifacts/pagecache/dpi150")
SAMPLES = "/home/yzx/doct/artifacts/data/MMLongBench/samples.json"
DEFAULT_MODEL = "/home/yzx/doct/artifacts/models/Qwen2.5-VL-3B-Instruct"
PROMPT = """These images are pages from a document. Question:
{q}

Answer the question using only these images. Return only JSON:
{{"answer": "<short answer>"}}"""


def norm(text):
    text = str(text or "").lower()
    text = re.sub(r"[\$,%]", "", text)
    text = re.sub(r"[^a-z0-9. -]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def correct(value, gold):
    a, b = norm(value), norm(gold)
    if not a or not b:
        return False
    if a == b or a in b or b in a:
        return True
    try:
        x, y = float(a.replace(",", "")), float(b.replace(",", ""))
        return abs(x - y) <= max(1e-6, 1e-4 * abs(y))
    except Exception:
        return False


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


def page_paths(doc, pages):
    stem = doc[:-4] if doc.lower().endswith(".pdf") else doc
    return [PAGES / stem / f"page_{p:04d}.png" for p in pages]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--max-width", type=int, default=900)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--load-bits", type=int, default=0)
    parser.add_argument("--out", type=str, default="e47_semantic_influence")
    args = parser.parse_args()
    samples = json.load(open(SAMPLES))
    rng = random.Random(args.seed)
    # Prefer 2-gold-page questions for the drop conditions, then 1-page questions.
    two = [s for s in samples
           if len(s.get("evidence_pages") or []) == 2
           and all((PAGES / (s["doc_id"][:-4] if s["doc_id"].lower().endswith('.pdf')
                             else s["doc_id"]) / f"page_{p:04d}.png").exists()
                   for p in s["evidence_pages"])]
    one = [s for s in samples
           if len(s.get("evidence_pages") or []) == 1
           and (PAGES / (s["doc_id"][:-4] if s["doc_id"].lower().endswith('.pdf')
                         else s["doc_id"]) / f"page_{s['evidence_pages'][0]:04d}.png").exists()]
    rng.shuffle(two)
    rng.shuffle(one)
    chosen = two[: args.n // 2] + one[: args.n // 2]
    kwargs = {"torch_dtype": torch.bfloat16, "device_map": args.device}
    if args.load_bits == 8:
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif args.load_bits == 4:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForImageTextToText.from_pretrained(args.model, **kwargs)
    processor = AutoProcessor.from_pretrained(args.model)

    def run(pages, question):
        images = []
        for path in page_paths(question["doc_id"], pages):
            image = Image.open(path).convert("RGB")
            if image.width > args.max_width:
                image = image.resize((args.max_width,
                                      int(image.height * args.max_width / image.width)))
            images.append(image)
        content = [{"type": "image", "image": im} for im in images]
        content.append({"type": "text", "text": PROMPT.format(q=question["question"])})
        message = processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False,
            add_generation_prompt=True)
        inputs = processor(text=message, images=images, return_tensors="pt").to(model.device)
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=48, do_sample=False)
        raw = processor.tokenizer.decode(generated[0][inputs["input_ids"].shape[1]:],
                                         skip_special_tokens=True)
        return parse(raw), len(images)

    out = []
    started = time.time()
    for i, question in enumerate(chosen):
        gold_pages = list(question["evidence_pages"])
        doc = question["doc_id"]
        stem = doc[:-4] if doc.lower().endswith(".pdf") else doc
        all_pages = sorted(int(p.stem.split("_")[1]) for p in (PAGES / stem).glob("page_*.png"))
        non_gold = [p for p in all_pages if p not in gold_pages]
        conditions = {"all": gold_pages}
        if len(gold_pages) == 2:
            conditions["drop_1"] = [gold_pages[1]]
            conditions["drop_2"] = [gold_pages[0]]
        if non_gold:
            conditions["add_distractor"] = gold_pages + [rng.choice(non_gold)]
        answers = {}
        for name, pages in conditions.items():
            answer, n_images = run(pages, question)
            answers[name] = {"pages": pages, "answer": answer,
                             "correct": correct(answer, question["answer"]),
                             "n_images": n_images}
            print(f"{i+1}/{len(chosen)} {name} {doc} pages={pages} -> {answer} "
                  f"gold={question['answer']}", flush=True)
        base = answers["all"]["answer"]
        out.append({"doc": doc, "question": question["question"], "gold": question["answer"],
                    "gold_pages": gold_pages, "conditions": answers,
                    "drop_changes": [n for n in ("drop_1", "drop_2")
                                     if n in answers and norm(answers[n]["answer"]) != norm(base)],
                    "add_changes": ("add_distractor" in answers
                                    and norm(answers["add_distractor"]["answer"]) != norm(base))})
    summary = {
        "n": len(out),
        "base_correct": sum(1 for r in out if r["conditions"]["all"]["correct"]),
        "drop_opportunities": sum(1 for r in out if len(r["gold_pages"]) == 2),
        "drop_changes": sum(len(r["drop_changes"]) for r in out),
        "add_opportunities": sum(1 for r in out if "add_distractor" in r["conditions"]),
        "add_changes": sum(1 for r in out if r["add_changes"]),
    }
    (OUT / f"{args.out}.json").write_text(json.dumps({"summary": summary, "rows": out},
                                                     indent=1) + "\n")
    (OUT / f"{args.out}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), "elapsed", round(time.time() - started, 1))


if __name__ == "__main__":
    main()