"""T105 E57: can a cheap VLM page preview predict answer change before reading?

E56's feature-based predictor did not beat ColPali rank. This experiment gives the VLM a
**low-resolution preview** of one candidate page plus the current provisional answer and asks:
could this page change the answer? The labels come from E49/E53's add-page counterfactual
(the non-gold page was added to the gold pages; did the answer change?).

If the preview judgment beats ColPali rank, it is a content-aware semantic decision-value
signal that works before a full read. If not, semantic influence is largely relevance.

Outputs: research/results/T105/e57_page_preview.json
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
PROMPT = """You are reading a long document. Question:
{q}

The pages read so far give this provisional answer:
{answer}

You are considering ONE additional page, shown as a low-resolution preview. Judging only
from the preview and the provisional answer, could this page contain information that would
change the answer? Return only JSON:
{{"change": true or false, "confidence": <0-1>}}"""


def auc(score, y):
    order = sorted(range(len(score)), key=lambda i: score[i])
    y = [y[i] for i in order]
    pos = sum(y)
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        return None
    ranks = list(range(1, len(y) + 1))
    return float((sum(r for r, v in zip(ranks, y) if v) - pos * (pos + 1) / 2) / (pos * neg))


def parse(raw):
    match = re.search(r"\{.*\}", raw, re.S)
    if match:
        try:
            data = json.loads(match.group(0))
            change = bool(data.get("change"))
            conf = float(data.get("confidence", 0.5))
            return (conf if change else 1 - conf), change, conf
        except Exception:
            pass
    low = raw.lower()
    change = ("true" in low) or ("yes" in low)
    return (0.75 if change else 0.25), change, 0.5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--width", type=int, default=300)
    parser.add_argument("--load-bits", type=int, default=8)
    parser.add_argument("--out", type=str, default="e57_page_preview")
    args = parser.parse_args()
    entries = json.load(open(TOPPAGES))["entries"]
    by_key = {(e["doc_id"], e["question"]): e["top_pages"] for e in entries.values()}
    rows = []
    for name in ("e49_lookup_large.json", "e53_semantic_large.json"):
        for row in json.load(open(OUT / name))["rows"]:
            cond = row.get("conditions", {}).get("add_distractor")
            if not cond:
                continue
            added = [p for p in cond["pages"] if p not in row["gold_pages"]]
            if not added:
                continue
            doc, q = row.get("doc") or row.get("doc_id"), row["question"]
            top = by_key.get((doc, q))
            if not top:
                continue
            page = added[-1]
            rank = top.index(page) + 1 if page in top else 31
            rows.append({"doc": doc, "question": q, "page": page, "rank": rank,
                         "answer": str(row.get("base_answer"))[:300],
                         "changed": bool(row.get("add_changes"))})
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
        stem = row["doc"][:-4] if row["doc"].lower().endswith(".pdf") else row["doc"]
        path = PAGES / stem / f"page_{row['page']:04d}.png"
        if not path.exists():
            continue
        image = Image.open(path).convert("RGB")
        image = image.resize((args.width, int(image.height * args.width / image.width)))
        prompt = PROMPT.format(q=row["question"], answer=row["answer"])
        content = [{"type": "image", "image": image},
                   {"type": "text", "text": prompt}]
        message = processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False,
            add_generation_prompt=True)
        inputs = processor(text=message, images=[image], return_tensors="pt").to(model.device)
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=48, do_sample=False)
        raw = processor.tokenizer.decode(generated[0][inputs["input_ids"].shape[1]:],
                                         skip_special_tokens=True)
        score, change, conf = parse(raw)
        out.append({**row, "score": score, "pred_change": change, "confidence": conf,
                    "raw": raw[:200]})
        print(f"{i+1}/{len(rows)} rank={row['rank']} changed={row['changed']} "
              f"pred={change} conf={conf}", flush=True)
    y = [int(r["changed"]) for r in out]
    summary = {
        "n": len(out),
        "changed_rate": round(sum(y) / len(y), 4) if y else None,
        "auc_preview": round(auc([r["score"] for r in out], y), 4) if y else None,
        "auc_colpali_rank": round(auc([-r["rank"] for r in out], y), 4) if y else None,
        "pred_change_rate": round(sum(1 for r in out if r["pred_change"]) / len(out), 4)
        if out else None,
    }
    (OUT / f"{args.out}.json").write_text(json.dumps({"summary": summary, "rows": out},
                                                     indent=1) + "\n")
    (OUT / f"{args.out}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), "elapsed", round(time.time() - started, 1))


if __name__ == "__main__":
    main()