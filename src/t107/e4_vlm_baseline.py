"""T107 E4: VLM page-image baseline on PubTables-QA (dev, evidence pages).

Strong end-to-end visual baseline: Qwen3-VL-8B (8-bit) reads the question's evidence page
image(s) (no gold table, no gold cells) and answers directly. Used to compare against the
text-on-gold-grid and program-compiler arms.

Run (GPU 3):
  PYTHONPATH=/home/yzx/doct/artifacts/T061/bnb046 CUDA_VISIBLE_DEVICES=3 \
    python -m src.t107.e4_vlm_baseline --split dev --limit 40
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")

from src.t107.e1_llm_binding import answer_ok  # noqa: E402

T107 = Path("research/results/T107")
IMG = Path("/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/images")
QA = "/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/data/test.jsonl"
DEFAULT_MODEL = "/home/yzx/doct/artifacts/models/Qwen3-VL-8B-Instruct"

PROMPT = """These images are pages from a scientific document containing table(s).

Question: {q}

Answer the question using only these pages. Return only JSON:
{{"answer": <number or string>}}"""


def image_paths(q):
    paths = []
    for pid in q.get("evidence_pages") or []:
        match = re.search(r"page_(\d+)$", pid)
        if not match:
            continue
        path = IMG / q["doc_id"] / f"page_{match.group(1)}.jpg"
        if path.exists():
            paths.append(path)
    return paths


def parse_answer(raw):
    match = re.search(r"\{.*\}", raw, re.S)
    if match:
        try:
            value = json.loads(match.group(0)).get("answer")
            if value is not None:
                return value
        except Exception:
            pass
    nums = re.findall(r"-?\d+(?:\.\d+)?", str(raw))
    return nums[-1] if nums else None


def select_sample(split, limit):
    import random
    split_data = json.load(open(T107 / "split.json"))
    docs = set(split_data["dev_docs"] if split == "dev" else split_data["heldout_docs"])
    rows = [json.loads(line) for line in open(T107 / "s1_binding_rows.jsonl")]
    rows = [r for r in rows if r.get("clean") and r["doc"] in docs
            and ";" not in str(r.get("answer", "")) and len(str(r.get("answer", ""))) <= 24]
    rng = random.Random(20261222)
    by_case = {}
    for row in rows:
        by_case.setdefault(row["case_name"], []).append(row)
    sample = []
    for case, group in by_case.items():
        rng.shuffle(group)
        sample.extend(group[:8])
    rng.shuffle(sample)
    return sample[:limit] if limit else sample


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="dev")
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", default="e4_vlm_baseline")
    parser.add_argument("--max-new", type=int, default=64)
    parser.add_argument("--max-width", type=int, default=1100)
    parser.add_argument("--qids-file", default=None)
    args = parser.parse_args()

    out_path = T107 / f"{args.out}.jsonl"
    done = set()
    if out_path.exists():
        for line in open(out_path):
            try:
                done.add(json.loads(line)["qid"])
            except Exception:
                pass
    if args.qids_file:
        from src.t107.common_sample import rows_for_qids
        sample = rows_for_qids(args.qids_file)
    else:
        sample = select_sample(args.split, 0)
    sample = [r for r in sample if r["qid"] not in done][: args.limit]
    print(f"todo {len(sample)} (done {len(done)})", flush=True)
    if not sample:
        return
    qa = {json.loads(line)["qid"]: json.loads(line) for line in open(QA)}

    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    kwargs = {"dtype": torch.bfloat16, "device_map": args.device}
    if "Qwen3-VL" in args.model or "Qwen3.5" in args.model:
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    model = AutoModelForImageTextToText.from_pretrained(args.model, **kwargs)
    processor = AutoProcessor.from_pretrained(args.model)
    print("loaded", flush=True)

    with out_path.open("a") as fh:
        for i, row in enumerate(sample):
            q = qa[row["qid"]]
            paths = image_paths(q)
            images = []
            for path in paths:
                im = Image.open(path).convert("RGB")
                if im.width > args.max_width:
                    im = im.resize((args.max_width, int(im.height * args.max_width / im.width)))
                images.append(im)
            if not images:
                fh.write(json.dumps({"qid": row["qid"], "skipped": "no_images"}) + "\n")
                fh.flush()
                continue
            content = [{"type": "image", "image": im} for im in images]
            content.append({"type": "text", "text": PROMPT.format(q=row["question"])})
            message = processor.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=False,
                add_generation_prompt=True)
            inputs = processor(text=message, images=images, return_tensors="pt").to(model.device)
            t0 = time.time()
            with torch.no_grad():
                generated = model.generate(**inputs, max_new_tokens=args.max_new,
                                           do_sample=False)
            raw = processor.tokenizer.decode(
                generated[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            answer = parse_answer(raw)
            rec = {
                "qid": row["qid"], "doc": row["doc"], "case_name": row["case_name"],
                "question": row["question"], "gold_answer": row["answer"],
                "pred_answer": answer, "answer_ok": answer_ok(answer, row["answer"]),
                "n_images": len(images), "seconds": round(time.time() - t0, 1),
                "raw": raw[:300],
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"{i+1}/{len(sample)} {row['qid']} ans_ok={rec['answer_ok']} "
                  f"{rec['seconds']}s", flush=True)

    rows = [json.loads(line) for line in open(out_path)]
    rows = [r for r in rows if "answer_ok" in r]
    summary = {
        "n": len(rows),
        "answer_ok": sum(r["answer_ok"] is True for r in rows),
        "answer_scored": sum(r["answer_ok"] is not None for r in rows),
        "by_case": {k: {"n": len(v), "answer_ok": sum(x["answer_ok"] is True for x in v)}
                    for k, v in ((k, [r for r in rows if r["case_name"] == k])
                                 for k in collections.Counter(r["case_name"] for r in rows))},
    }
    (T107 / f"{args.out}_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()