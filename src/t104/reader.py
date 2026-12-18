"""T104 VLM reader: answer a question from a set of page images.

One frozen prompt family; per-sample JSONL output keyed by sha256 of inputs.
"""
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import torch
from PIL import Image

MODEL = "/home/yzx/doct/artifacts/models/Qwen3-VL-8B-Instruct"
PNG_ROOT = Path("/home/yzx/doct/artifacts/pagecache/dpi150")
PROMPT_VERSION = "v2"

SET_PROMPT = """You are reading {k} pages of a long document. They are the only pages you have.
Question: {q}
Expected answer format: {fmt}

Do all of the following:
1. Identify the scope/set the question refers to (e.g. a section, a list, a table).
2. List every item that satisfies the question, each with the page number where you found it.
   Copy items literally; do not invent.
3. Decide whether these pages are SUFFICIENT to answer the question completely.
   Say false if the set/section may continue on a page you cannot see, or if a needed
   operand, column, unit or member is missing.
4. If not sufficient, name the missing evidence type and where you would look next.

Return only JSON with keys: "scope", "items" (list of {{"text":..., "page":...}}),
"sufficient" (true/false), "missing" (string, empty if sufficient), "answer".
For an integer count, "answer" must equal the number of items. For a list, "answer" must
be the list of item texts in the requested order. Never put prose in "answer"."""


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def parse_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        try:
            return json.loads(m.group(0).replace("\n", " "))
        except Exception:
            return None


def resize(img, max_w=1000):
    w, h = img.size
    if w <= max_w:
        return img
    return img.resize((max_w, round(h * max_w / w)), Image.LANCZOS)


class Reader:
    def __init__(self, device="cuda:0"):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        t = time.time()
        self.model = AutoModelForImageTextToText.from_pretrained(
            MODEL, torch_dtype=torch.bfloat16, device_map=device)
        self.proc = AutoProcessor.from_pretrained(MODEL)
        print(f"reader loaded in {time.time()-t:.1f}s", file=sys.stderr)

    def read(self, question, page_nums, fmt="Int", doc_id=None, max_new_tokens=420):
        imgs = []
        max_w = 900 if len(page_nums) <= 4 else 740
        for p in page_nums:
            path = PNG_ROOT / (doc_id[:-4] if doc_id.endswith(".pdf") else doc_id) / f"page_{p:04d}.png"
            imgs.append(resize(Image.open(path).convert("RGB"), max_w))
        content = [{"type": "image", "image": img} for img in imgs]
        content.append({"type": "text", "text": SET_PROMPT.format(
            k=len(imgs), q=question, fmt=fmt)})
        msgs = [{"role": "user", "content": content}]
        text = self.proc.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = self.proc(text=[text], images=imgs, return_tensors="pt").to(self.model.device)
        t = time.time()
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        raw = self.proc.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                         skip_special_tokens=True)
        return raw, parse_json(raw), round(time.time() - t, 2)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    sample = [json.loads(l) for l in open(
        "research/results/T104/phase1_sample.jsonl")]
    if mode == "smoke":
        sel = [s for s in sample if s["task"] == "count"][:4] + \
              [s for s in sample if s["task"] == "enumerate"][:2]
        pages_for = lambda s: s["gold"]
    elif mode == "oracle":
        pool = [s for s in sample if s["split"] == "dev"
                and s["task"] in ("count", "enumerate")]
        sel = pool[:24]
        pages_for = lambda s: s["gold"]
    elif mode == "oracle2":
        pool = [s for s in sample if s["split"] == "dev"
                and s["task"] in ("lookup", "enumerate", "compare", "derive")]
        sel = [s for s in pool if s["task"] == "enumerate"][:14] + \
              [s for s in pool if s["task"] == "lookup"][:20] + \
              [s for s in pool if s["task"] in ("compare", "derive")][:10]
        pages_for = lambda s: s["gold"]
    else:
        sel = sample
        pages_for = lambda s: s["gold"]
    reader = Reader(device="cuda:0")
    out_path = Path(f"research/results/T104/reader_{mode}.jsonl")
    done = set()
    if out_path.exists():
        done = {json.loads(l)["key"] for l in out_path.open()}
    with out_path.open("a", encoding="utf-8") as f:
        for s in sel:
            key = digest({"doc": s["doc_id"], "q": s["question"], "pages": pages_for(s),
                          "prompt": PROMPT_VERSION})
            if key in done:
                continue
            raw, parsed, secs = reader.read(s["question"], pages_for(s), s["fmt"],
                                            s["doc_id"])
            rec = {"key": key, "doc_id": s["doc_id"], "question": s["question"],
                   "gold": s["gold"], "pages": pages_for(s), "task": s["task"],
                   "fmt": s["fmt"], "raw": raw, "parsed": parsed, "secs": secs}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(s["task"], "|", s["question"][:60], "|", raw[:120].replace("\n", " "),
                  flush=True)


if __name__ == "__main__":
    main()