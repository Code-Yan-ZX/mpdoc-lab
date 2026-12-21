"""T105 E48: semantic page influence on the 12 T104 lookup dev questions.

E47's random 20-question sample had a weak base reader (7–8/20), so page-level influence was
confounded. T104's 12 dev lookup questions have a strong 8B base (9/12 judged correct on gold
pages). This experiment uses that sample and the same JSON prompt:

  - base answer from T104's judged 8B run (gold pages);
  - drop each gold page (2–3-page questions);
  - add one nearby non-gold page.

The question is whether a gold page is decision-relevant: if removing it changes a
base-correct answer, the page is pivotal; if adding a non-gold page changes it, the page has
influence (usually harm).

Outputs: research/results/T105/e48_lookup_influence.json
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
    if isinstance(text, (list, tuple)):
        return " ".join(norm(x) for x in text)
    return re.sub(r"\s+", " ", str(text or "").lower()).strip()


def parse(raw):
    match = re.search(r"\{.*\}", raw, re.S)
    if match:
        try:
            return json.loads(match.group(0)).get("answer")
        except Exception:
            pass
    return raw.strip()[:120]


def tokens(text):
    return re.findall(r"[a-z0-9.]+", str(text or "").lower())


def correct_norm(answer, gold):
    a, g = tokens(answer), tokens(gold)
    if not a or not g:
        return False
    return a == g or set(a) == set(g) or " ".join(a) in " ".join(g) or " ".join(g) in " ".join(a)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--max-width", type=int, default=900)
    parser.add_argument("--load-bits", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="e48_lookup_influence")
    args = parser.parse_args()
    judged = {}
    for line in open(ROOT / "ablate_qwen3vl8b_json_gpt6luna.jsonl"):
        row = json.loads(line)
        judged[(row["doc_id"], row["question"])] = row
    sample = {(r["doc_id"], r["question"]): r
              for r in map(json.loads, open(ROOT / "phase1_sample.jsonl"))}
    # The same 12 dev lookup questions as T104's ablation.
    selected = []
    seen = set()
    for line in open(ROOT / "ablate_reader.jsonl"):
        row = json.loads(line)
        key = (row["doc_id"], row["question"])
        if (row["task"] == "lookup" and row["model"] == "qwen3vl8b"
                and row["prompt"] == "json" and key not in seen):
            seen.add(key)
            selected.append(row)
    rng = random.Random(args.seed)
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

    out = []
    started = time.time()
    for i, row in enumerate(selected):
        key = (row["doc_id"], row["question"])
        meta = sample.get(key, {})
        fmt = meta.get("fmt", "Str")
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
            answer = run(row["doc_id"], pages, row["question"], fmt)
            answers[name] = {"pages": pages, "answer": answer}
            print(f"{i+1}/{len(selected)} {name} {row['doc_id']} pages={pages} -> {answer}",
                  flush=True)
        base = answers["base"]["answer"]
        judged_row = judged.get(key, {})
        out.append({"doc": row["doc_id"], "question": row["question"],
                    "gold_pages": gold_pages, "fmt": fmt,
                    "base_judged_correct": bool(judged_row.get("score")),
                    "base_correct": correct_norm(base, judged_row.get("ground_truth")),
                    "base_answer": base,
                    "conditions": answers,
                    "drop_changes": [n for n in answers if n.startswith("drop_")
                                     and norm(answers[n]["answer"]) != norm(base)],
                    "add_changes": ("add_distractor" in answers
                                    and norm(answers["add_distractor"]["answer"]) != norm(base))})
    summary = {
        "n": len(out),
        "base_judged_correct": sum(1 for r in out if r["base_judged_correct"]),
        "base_correct_norm": sum(1 for r in out if r["base_correct"]),
        "drop_opportunities": sum(len(r["gold_pages"]) for r in out
                                  if len(r["gold_pages"]) > 1),
        "drop_changes": sum(len(r["drop_changes"]) for r in out),
        "add_opportunities": sum(1 for r in out if "add_distractor" in r["conditions"]),
        "add_changes": sum(1 for r in out if r["add_changes"]),
    }
    base_ok = [r for r in out if r["base_correct"]]
    summary["base_ok_drop_opportunities"] = sum(
        len(r["gold_pages"]) for r in base_ok if len(r["gold_pages"]) > 1)
    summary["base_ok_drop_changes"] = sum(len(r["drop_changes"]) for r in base_ok)
    summary["base_ok_add_opportunities"] = sum(
        1 for r in base_ok if "add_distractor" in r["conditions"])
    summary["base_ok_add_changes"] = sum(1 for r in base_ok if r["add_changes"])
    (OUT / f"{args.out}.json").write_text(json.dumps({"summary": summary, "rows": out},
                                                     indent=1) + "\n")
    (OUT / f"{args.out}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), "elapsed", round(time.time() - started, 1))


if __name__ == "__main__":
    main()