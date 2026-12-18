"""T104 coarse-to-fine acquisition: contact-sheet page screening with a VLM.

The model sees thumbnails of every page (with printed page numbers) and predicts which
pages to read at full resolution. No gold information is used.
"""
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw

PNG_ROOT = Path("/home/yzx/doct/artifacts/pagecache/dpi150")
MODEL = "/home/yzx/doct/artifacts/models/Qwen3-VL-8B-Instruct"
PROMPT_VERSION = "contact_v1"
THUMB = 190
COLS = 6
PER_SHEET = 36

PROMPT = """This image is a contact sheet of {n} document pages. Every thumbnail has its page number printed.
Question: {q}
Task type: {task}

Decide which pages must be read at full resolution to answer this question.
- For a count or list of visual items (charts, figures, photos, tables), identify every page
  that appears to contain such an item.
- For a set defined by a section or scope, include the pages of that section.
- If a list or table may continue onto the next page, include that page too.
Return only JSON: {{"pages": [page numbers], "evidence_kind": "chart|figure|table|text|list", "reason": "short"}}"""


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def sheet(doc_id, page_nums, path):
    stem = doc_id[:-4] if doc_id.endswith(".pdf") else doc_id
    thumbs = []
    for p in page_nums:
        src = PNG_ROOT / stem / f"page_{p:04d}.png"
        im = Image.open(src).convert("RGB")
        w, h = im.size
        im = im.resize((THUMB, round(h * THUMB / w)), Image.LANCZOS)
        canvas = Image.new("RGB", (THUMB, im.height + 22), "white")
        canvas.paste(im, (0, 22))
        d = ImageDraw.Draw(canvas)
        d.text((4, 4), str(p), fill="red")
        thumbs.append(canvas)
    rows = math.ceil(len(thumbs) / COLS)
    cw = max(t.width for t in thumbs) + 6
    ch = max(t.height for t in thumbs) + 6
    out = Image.new("RGB", (COLS * cw + 6, rows * ch + 6), "white")
    for i, t in enumerate(thumbs):
        out.paste(t, (6 + (i % COLS) * cw, 6 + (i // COLS) * ch))
    out.save(path)
    return out


class Screener:
    def __init__(self, device="cuda:0"):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.model = AutoModelForImageTextToText.from_pretrained(
            MODEL, torch_dtype=torch.bfloat16, device_map=device)
        self.proc = AutoProcessor.from_pretrained(MODEL)

    def screen(self, doc_id, page_nums, question, task, tmp="/tmp/t104_sheet.png"):
        img = sheet(doc_id, page_nums, tmp)
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": PROMPT.format(n=len(page_nums), q=question, task=task)}]}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
        inputs = self.proc(text=[text], images=[img], return_tensors="pt").to(self.model.device)
        t = time.time()
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=300, do_sample=False)
        raw = self.proc.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                         skip_special_tokens=True)
        m = re.search(r"\{.*\}", raw, re.S)
        parsed = None
        if m:
            try:
                parsed = json.loads(m.group(0))
            except Exception:
                parsed = None
        return raw, parsed, round(time.time() - t, 2)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    ref = {r["doc_id"] + "::" + r["question"]: r for r in
           map(json.loads, open("research/results/T104/phase1_reference.jsonl"))}
    sample = [json.loads(l) for l in open("research/results/T104/phase1_sample.jsonl")]
    if mode == "smoke":
        sel = [s for s in sample if s["split"] == "dev" and s["task"] == "count"][:10]
    else:
        sel = [s for s in sample if s["split"] == "dev" and s["task"] in ("count", "enumerate")]
    scr = Screener()
    out_path = Path(f"research/results/T104/contact_{mode}.jsonl")
    done = set()
    if out_path.exists():
        done = {json.loads(l)["key"] for l in out_path.open()}
    with out_path.open("a", encoding="utf-8") as f:
        for s in sel:
            key = digest({"doc": s["doc_id"], "q": s["question"], "pages": s["n_pages"],
                          "prompt": PROMPT_VERSION})
            if key in done:
                continue
            pages = list(range(1, s["n_pages"] + 1))
            # chunk sheets of 36 pages; ask per sheet, merge
            allp = []
            raws = []
            secs = 0.0
            for i in range(0, len(pages), PER_SHEET):
                chunk = pages[i:i + PER_SHEET]
                raw, parsed, sec = scr.screen(s["doc_id"], chunk, s["question"], s["task"])
                raws.append(raw)
                secs += sec
                if parsed:
                    allp += [int(x) for x in parsed.get("pages", [])
                             if str(x).isdigit() or isinstance(x, int)]
            allp = sorted(set(p for p in allp if 1 <= p <= s["n_pages"]))
            rec = {"key": key, "doc_id": s["doc_id"], "question": s["question"],
                   "gold": s["gold"], "task": s["task"], "n_pages": s["n_pages"],
                   "pred_pages": allp, "raw": raws, "secs": secs}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            hit = len(set(allp) & set(s["gold"])) / len(s["gold"])
            print(f"{s['task']} gold={s['gold'][:5]} pred={allp[:8]} recall={hit:.2f} {secs:.0f}s",
                  flush=True)


if __name__ == "__main__":
    main()