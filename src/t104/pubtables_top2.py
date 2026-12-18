"""PubTables-QA pilot: top-2 column obligation over multi-page tables.

For questions of the form "difference/ratio between the largest and second-largest values
in column X", parse the evidence pages with POTATR, ground X against the table headers with
a closed-vocabulary LLM choice, merge values across pages, and compute.
"""
import json
import os
import re
import sys
from pathlib import Path

import pymupdf
import torch
from PIL import Image

sys.path.insert(0, ".")
sys.path.insert(0, "/DataDisk2/yzx/doct/artifacts/T090/potatr/vendor/src")

ROOT = Path("research/results/T104")
PDF = Path("/DataDisk2/yzx/doct/artifacts/T093/pdfs")
CONFIG = "/DataDisk2/yzx/doct/artifacts/T090/potatr/vendor/configs/model/potatr_v1.json"
WEIGHTS = "/DataDisk2/yzx/doct/artifacts/T090/potatr/POTATR-v1.1-Pub.safetensors"
LLM = "/home/yzx/doct/artifacts/models/Qwen3.5-9B"
COL_PROMPT = """The table on this page has these column headers (with column indices):
{headers}

Question: {q}

Which column does the question ask about? Choose exactly one index from the list.
Return only JSON: {{"column": <index>}}"""


def infer_page(model, args, doc, page_no):
    page = doc[page_no - 1]
    words = page.get_text("words")
    pixels = page.get_pixmap(dpi=100, colorspace=pymupdf.csRGB, alpha=False)
    img = Image.frombytes("RGB", (pixels.width, pixels.height), pixels.samples)
    scale = 100 / 72
    to_img = page.rotation_matrix * pymupdf.Matrix(scale, scale)
    tokens = [{"bbox": list(pymupdf.Rect(w[:4]) * to_img), "text": w[4],
               "block_num": w[5], "line_num": w[6], "span_num": w[7]} for w in words]
    from potatr import inference
    parsed, _ = inference.run_on_page(model, args, img, tokens)
    return parsed


def num(s):
    t = str(s).replace(",", "").replace("$", "").strip()
    if t in ("", "-", "–", "—", "NA", "N/A"):
        return None
    m = re.search(r"-?\d+(?:\.\d+)?", t)
    if not m:
        return None
    return float(m.group(0))


def main():
    qs = [json.loads(l) for l in open("research/results/T097/pubtables_qa_v3_test.jsonl")]
    have = {os.path.splitext(os.path.basename(p))[0]
            for p in PDF.glob("*.pdf")}
    sel = []
    for x in qs:
        if x["doc_id"] not in have:
            continue
        ql = x["question"].lower()
        if "second-largest" not in ql and "second largest" not in ql:
            continue
        if not re.search(r"difference|ratio", ql):
            continue
        sel.append(x)
    print("questions", len(sel), flush=True)
    from potatr import inference
    model, margs = inference.load_model([CONFIG], WEIGHTS, "cpu")
    from transformers import AutoModelForImageTextToText, AutoProcessor
    lm = AutoModelForImageTextToText.from_pretrained(
        LLM, torch_dtype=torch.bfloat16, device_map="cuda:0")
    lp = AutoProcessor.from_pretrained(LLM)
    out = []
    for x in sel:
        pages = [p for p in (x.get("evidence_pages_printed") or []) if isinstance(p, int)]
        doc = pymupdf.open(PDF / (x["doc_id"] + ".pdf"))
        # header -> column index candidates and per-column values
        headers = {}
        col_vals = {}
        cell_log = []
        for p in pages:
            if p < 1 or p > len(doc):
                continue
            for t in infer_page(model, margs, doc, p):
                for c in t["cells"]:
                    txt = (c.get("cell_text") or "").strip()
                    cols = c.get("column_nums") or []
                    if c.get("header") and cols:
                        for ci in cols:
                            if txt:
                                headers.setdefault(ci, []).append(txt)
                    if not c.get("header") and cols:
                        v = num(txt)
                        if v is not None:
                            for ci in cols:
                                col_vals.setdefault(ci, []).append(v)
                    cell_log.append({"p": p, "text": txt, "cols": cols,
                                     "header": bool(c.get("header"))})
        doc.close()
        hlist = [{"index": ci, "labels": list(dict.fromkeys(v))} for ci, v in sorted(headers.items())]
        prompt = COL_PROMPT.format(headers=json.dumps(hlist, ensure_ascii=False), q=x["question"])
        msg = lp.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": prompt}]}],
                                     tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp = lp(text=msg, return_tensors="pt").to("cuda:0")
        with torch.no_grad():
            o = lm.generate(**inp, max_new_tokens=30, do_sample=False)
        raw = lp.tokenizer.decode(o[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        m = re.search(r"\{.*\}", raw, re.S)
        ci = None
        if m:
            try:
                ci = json.loads(m.group(0)).get("column")
            except Exception:
                ci = None
        vals = sorted(col_vals.get(ci, []), reverse=True) if ci is not None else []
        if len(vals) < 2:
            value = None
        elif "ratio" in x["question"].lower():
            value = vals[0] / vals[1] if vals[1] else None
        else:
            value = vals[0] - vals[1]
        out.append({"qid": x["qid"], "doc_id": x["doc_id"], "question": x["question"],
                    "answer": x["answer"], "pages": pages, "column": ci,
                    "headers": hlist, "values": vals[:8], "value": value})
        print(x["qid"], "col", ci, "vals", vals[:4], "->", value, flush=True)
    (ROOT / "pubtables_top2.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()