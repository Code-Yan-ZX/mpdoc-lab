"""T105 E38: when does targeted reading pay? Evidence-space scaling on natural QA.

The same natural row-cell questions, the same reader and prompt, but the number of
unobserved pages the reader must search through is varied:

  K=0   only the question's annotated evidence pages (targeted)
  K>0   the evidence pages plus K distractor pages from the same document, shuffled

If the reader is capacity-limited, accuracy falls with K for the full bundle while the
targeted arm stays flat: the value of deciding *what to read* grows with the evidence-space
size. If accuracy is flat, the reader ignores distractors at this scale and targeting has
no end-to-end value here.

The distractors are real pages of the same document, so this is not synthetic noise.

Outputs:
  research/results/T105/e38_context_scaling.json
  research/results/T105/e38_context_scaling_summary.json
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import re
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, ".")
from src.t105.e21_vlm_images import IMG, parse_values  # noqa: E402

ROOT = Path("research/results/T104")
OUT = Path("research/results/T105")
DEFAULT_MODEL = "/home/yzx/doct/artifacts/models/Qwen2.5-VL-3B-Instruct"
PROMPT = """These images are pages from a document. Question:
{q}

Find the table the question refers to and extract the two values it asks about, in the
order the question mentions them. Do not compute anything. Return only JSON:
{{"first_value": <number or null>, "second_value": <number or null>}}"""


def target_paths(q):
    paths = []
    for pid in q.get("evidence_pages") or []:
        match = re.search(r"page_(\d+)$", pid)
        if not match:
            continue
        path = IMG / q["doc_id"] / f"page_{match.group(1)}.jpg"
        if path.exists():
            paths.append(path)
    return paths


def document_pages(doc):
    return sorted(IMG.glob(f"{doc}/page_*.jpg"))


def sample_distractors(doc, targets, k, rng, pool, hard_pages=None):
    target_set = {p.name for p in targets}
    if hard_pages:
        hard = [IMG / doc / f"page_{p}.jpg" for p in hard_pages
                if (IMG / doc / f"page_{p}.jpg").exists()]
        hard = [p for p in hard if p.name not in target_set]
        rng.shuffle(hard)
        chosen = hard[:k]
    else:
        chosen = []
    same = [p for p in document_pages(doc) if p.name not in target_set
            and p not in chosen]
    rng.shuffle(same)
    chosen += same[: max(0, k - len(chosen))]
    if len(chosen) < k:
        others = [p for p in pool if p.parent.name != doc]
        rng.shuffle(others)
        chosen += others[: k - len(chosen)]
    return chosen[:k]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--ks", type=str, default="0,2,4,8")
    parser.add_argument("--max-width", type=int, default=700)
    parser.add_argument("--out", type=str, default="e38_context_scaling")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hard", action="store_true",
                        help="sample distractors from the document's table/evidence pages")
    args = parser.parse_args()
    ks = [int(x) for x in args.ks.split(",") if x]
    rows = json.load(open(ROOT / "pubtables_cell_full.json"))
    if args.limit:
        rows = rows[: args.limit]
    qmap = {json.loads(line)["qid"]: json.loads(line)
            for line in open("/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/data/test.jsonl")}
    pool = [p for p in IMG.glob("*/page_*.jpg")]
    hard_pool = {}
    if args.hard:
        from collections import defaultdict
        pages_by_doc = defaultdict(set)
        for item in qmap.values():
            for pid in item.get("evidence_pages") or []:
                match = re.search(r"page_(\d+)$", pid)
                if match:
                    pages_by_doc[item["doc_id"]].add(int(match.group(1)))
        hard_pool = {doc: sorted(pages) for doc, pages in pages_by_doc.items()}
    rng = random.Random(args.seed)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map=args.device)
    processor = AutoProcessor.from_pretrained(args.model)
    out = []
    started = time.time()
    for i, row in enumerate(rows):
        q = qmap.get(row["qid"])
        if not q:
            continue
        targets = target_paths(q)
        if not targets:
            continue
        for k in ks:
            distractors = sample_distractors(
                q["doc_id"], targets, k, rng, pool,
                hard_pool.get(q["doc_id"]) if args.hard else None) if k else []
            paths = targets + distractors
            rng.shuffle(paths)
            images = []
            for path in paths:
                image = Image.open(path).convert("RGB")
                if args.max_width and image.width > args.max_width:
                    image = image.resize((args.max_width,
                                          int(image.height * args.max_width / image.width)))
                images.append(image)
            content = [{"type": "image", "image": im} for im in images]
            content.append({"type": "text", "text": PROMPT.format(q=q["question"])})
            message = processor.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=False,
                add_generation_prompt=True)
            inputs = processor(text=message, images=images, return_tensors="pt").to(model.device)
            with torch.no_grad():
                generated = model.generate(**inputs, max_new_tokens=80, do_sample=False)
            raw = processor.tokenizer.decode(generated[0][inputs["input_ids"].shape[1]:],
                                             skip_special_tokens=True)
            first, second = parse_values(raw)
            op = (row.get("schema") or {}).get("op") or "diff"
            value = None
            if first is not None and second is not None:
                value = first / second if op == "ratio" and second else (
                    abs(first - second) if op != "ratio" else None)
            out.append({"qid": row["qid"], "doc": q["doc_id"], "k": k,
                        "gold": row["answer"], "first": first, "second": second,
                        "value": value, "n_images": len(images),
                        "pixels": sum(im.width * im.height for im in images),
                        "raw": raw[:300]})
            print(f"{i+1}/{len(rows)} k={k} {row['qid']} {first},{second}->{value} "
                  f"gold {row['answer']}", flush=True)

    def correct(value, gold):
        try:
            return value is not None and abs(float(value) - float(
                str(gold).replace(",", ""))) <= max(1e-6, 1e-4 * abs(float(gold)))
        except Exception:
            return False

    summary = {}
    for k in ks:
        subset = [r for r in out if r["k"] == k]
        summary[str(k)] = {
            "n": len(subset),
            "extracted": sum(1 for r in subset if r["first"] is not None
                             and r["second"] is not None),
            "correct": sum(1 for r in subset if correct(r["value"], r["gold"])),
            "accuracy": round(sum(1 for r in subset if correct(r["value"], r["gold"]))
                              / len(subset), 4) if subset else None,
            "mean_images": round(sum(r["n_images"] for r in subset) / len(subset), 2)
            if subset else None,
        }
    (OUT / f"{args.out}.json").write_text(json.dumps(out, indent=1) + "\n")
    (OUT / f"{args.out}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), "elapsed", round(time.time() - started, 1))


if __name__ == "__main__":
    main()