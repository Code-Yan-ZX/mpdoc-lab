"""T105 E17: scale the simple column-sum family to the full PubTables-QA set.

T104's sum result used 40 selected questions; the full regex family has 85. This script
re-parses each question's evidence pages with POTATR (CPU), selects the named column with a
heuristic header matcher (falling back to a text LLM), and sums the parsed values.

The parser and the scoring rule are fixed from T104. The run reports the full-family
denominator and the selection-method split; it does not tune prompts on failures.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import pymupdf

sys.path.insert(0, ".")
sys.path.insert(0, "/DataDisk2/yzx/doct/artifacts/T090/potatr/vendor/src")
sys.path.insert(0, "/DataDisk2/yzx/doct/artifacts/T090/potatr/deps")

ROOT = Path("research/results/T104")
OUT = Path("research/results/T105")
CACHE = OUT / "sum_grids"
PDF = Path("/DataDisk2/yzx/doct/artifacts/T104/pubtables_pdfs")
CONFIG = "/DataDisk2/yzx/doct/artifacts/T090/potatr/vendor/configs/model/potatr_v1.json"
WEIGHTS = "/DataDisk2/yzx/doct/artifacts/T090/potatr/POTATR-v1.1-Pub.safetensors"
LLM = "/home/yzx/doct/artifacts/models/Qwen3.5-9B"
COND = re.compile(r"at least|at most|greater than|less than|where|only those|whose|filter|"
                  r"for the rows|for rows|among|excluding|includ")
STOP = set("the a an of in on for to and or is are was were what which how many much "
           "according table column row value values total all".split())


def toks(text):
    return {w for w in re.findall(r"[a-z0-9]+", str(text).lower())
            if len(w) > 1 and w not in STOP}


def num(text):
    text = str(text).replace(",", "").replace("$", "").replace("%", "").strip()
    if not re.fullmatch(r"-?\d+(?:\.\d+)?", text):
        return None
    return float(text)


def is_simple_sum(q):
    s = q["question"].lower()
    if not re.search(r"\b(total|sum|combined total|add up)\b", s):
        return False
    if COND.search(s):
        return False
    if not re.search(r"\b(all|entire|across|visible|both pages|multi-page)\b", s):
        return False
    return bool(re.fullmatch(r"-?\d+(\.\d+)?", str(q["answer"]).strip()))


def extract_phrase(question):
    patterns = [
        r"under (?:the )?[\"“]?(.+?)[\"”]?(?: column| values| entries|$)",
        r"in the [\"“]?(.+?)[\"”]? column",
        r"of the [\"“]?(.+?)[\"”]? column",
        r"[\"“](.+?)[\"”] column",
    ]
    for pattern in patterns:
        match = re.search(pattern, question, re.I)
        if match:
            phrase = match.group(1).strip(" ,.;")
            if len(phrase) > 1:
                return phrase
    return None


def best_header(headers, phrase):
    best = (0.0, None)
    pt = toks(phrase)
    for ci, labels in headers.items():
        for label in labels:
            lt = toks(label)
            if not pt or not lt:
                continue
            score = len(pt & lt) / len(pt | lt)
            if label.lower() in phrase.lower() or phrase.lower() in label.lower():
                score = max(score, 0.8)
            if score > best[0]:
                best = (score, ci)
    return best if best[0] >= 0.5 else (0.0, None)


def parse(question, model, margs):
    path = PDF / (question["doc_id"] + ".pdf")
    if not path.exists():
        return None
    doc = pymupdf.open(path)
    pages = [p for p in (question.get("evidence_pages_printed") or []) if isinstance(p, int)]
    from PIL import Image
    from potatr import inference
    per_page = {}
    for page_no in pages:
        if page_no < 1 or page_no > len(doc):
            continue
        page = doc[page_no - 1]
        words = page.get_text("words")
        pixels = page.get_pixmap(dpi=100, colorspace=pymupdf.csRGB, alpha=False)
        img = Image.frombytes("RGB", (pixels.width, pixels.height), pixels.samples)
        scale = 100 / 72
        to_img = page.rotation_matrix * pymupdf.Matrix(scale, scale)
        tokens = [{"bbox": list(pymupdf.Rect(w[:4]) * to_img), "text": w[4],
                   "block_num": w[5], "line_num": w[6], "span_num": w[7]} for w in words]
        parsed, _ = inference.run_on_page(model, margs, img, tokens)
        headers, col_vals = {}, {}
        for table in parsed:
            for cell in table["cells"]:
                text = (cell.get("cell_text") or "").strip()
                cols = cell.get("column_nums") or []
                if not text or not cols:
                    continue
                if cell.get("header"):
                    for ci in cols:
                        headers.setdefault(ci, []).append(text)
                else:
                    value = num(text)
                    if value is not None:
                        for ci in cols:
                            col_vals.setdefault(ci, []).append(value)
        per_page[str(page_no)] = {"headers": headers, "col_vals": col_vals}
    doc.close()
    return per_page


def merge(per_page):
    headers, values = {}, {}
    for data in per_page.values():
        for ci, labels in data["headers"].items():
            headers.setdefault(int(ci), []).extend(labels)
        for ci, vals in data["col_vals"].items():
            values.setdefault(int(ci), []).extend(vals)
    return headers, values


def llm_column(headers, question, lm, lp):
    import torch
    prompt = ("The table has these column headers (index -> labels):\n"
              + json.dumps([{"index": ci, "labels": list(dict.fromkeys(v))}
                            for ci, v in sorted(headers.items())], ensure_ascii=False)
              + f"\n\nQuestion: {question}\n\nWhich column does the question ask about? "
                "Choose exactly one index. Return only JSON: {\"column\": <index>}")
    msg = lp.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": prompt}]}],
                                 tokenize=False, add_generation_prompt=True,
                                 enable_thinking=False)
    inp = lp(text=msg, return_tensors="pt").to(lm.device)
    with torch.no_grad():
        out = lm.generate(**inp, max_new_tokens=30, do_sample=False)
    raw = lp.tokenizer.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        return None
    try:
        return int(json.loads(match.group(0)).get("column"))
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--parse", action="store_true")
    parser.add_argument("--force-llm", action="store_true")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    questions = [json.loads(line) for line in
                 open("/DataDisk2/yzx/doct/artifacts/T104/pubtables_qa_v3/data/test.jsonl")]
    questions = [q for q in questions if is_simple_sum(q)
                 and (PDF / (q["doc_id"] + ".pdf")).exists()]
    if args.limit:
        questions = questions[: args.limit]
    print("questions", len(questions), flush=True)

    if args.parse:
        from src.t105.e8_rowcell_binding import _install_pylcs_shim
        _install_pylcs_shim()
        from potatr import inference
        model, margs = inference.load_model([CONFIG], WEIGHTS, "cpu")
        started = time.time()
        for i, q in enumerate(questions):
            path = CACHE / (q["qid"] + ".json")
            if path.exists():
                continue
            parsed = parse(q, model, margs)
            if parsed is not None:
                path.write_text(json.dumps(parsed))
            print(f"{i+1}/{len(questions)} {q['qid']} {time.time()-started:.1f}s", flush=True)

    # Column selection: heuristic first, LLM fallback for unresolved headers.
    need_llm = []
    rows = []
    for q in questions:
        path = CACHE / (q["qid"] + ".json")
        if not path.exists():
            continue
        headers, values = merge(json.loads(path.read_text()))
        phrase = extract_phrase(q["question"])
        score, ci = (best_header(headers, phrase) if phrase else (0.0, None))
        if args.force_llm:
            ci = None
        rows.append({"q": q, "headers": headers, "values": values,
                     "phrase": phrase, "ci": ci, "score": score, "method": "heuristic"})
        if ci is None:
            need_llm.append(len(rows) - 1)

    if need_llm:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
        quant = BitsAndBytesConfig(load_in_8bit=True)
        lm = AutoModelForImageTextToText.from_pretrained(
            LLM, quantization_config=quant, device_map="cuda:2")
        lp = AutoProcessor.from_pretrained(LLM)
        for idx in need_llm:
            row = rows[idx]
            ci = llm_column(row["headers"], row["q"]["question"], lm, lp)
            row["ci"] = ci
            row["method"] = "llm"

    out = []
    for row in rows:
        vals = row["values"].get(row["ci"], []) if row["ci"] is not None else []
        value = sum(vals) if vals else None
        out.append({
            "qid": row["q"]["qid"], "doc_id": row["q"]["doc_id"],
            "question": row["q"]["question"], "answer": row["q"]["answer"],
            "phrase": row["phrase"], "method": row["method"], "column": row["ci"],
            "n_values": len(vals), "value": value,
            "headers": [{"index": ci, "labels": list(dict.fromkeys(v))}
                        for ci, v in sorted(row["headers"].items())],
        })
    (OUT / "e17_sum_scale.json").write_text(json.dumps(out, indent=1))

    def correct(value, gold):
        if value is None:
            return 0
        text = str(gold).strip()
        decimals = len(text.split(".")[1]) if "." in text else 0
        return int(abs(value - float(text)) <= 0.5 * 10 ** -decimals + 1e-6)

    for method in ("heuristic", "llm", "all"):
        sub = [r for r in out if method == "all" or r["method"] == method]
        answered = [r for r in sub if r["value"] is not None]
        ok = [r for r in answered if correct(r["value"], r["answer"])]
        print(method, "n", len(sub), "answered", len(answered), "correct", len(ok),
              "precision", round(len(ok) / len(answered), 4) if answered else None)
    summary = {
        "n": len(out), "answered": sum(1 for r in out if r["value"] is not None),
        "correct": sum(1 for r in out if correct(r["value"], r["answer"])),
        "heuristic": sum(1 for r in out if r["method"] == "heuristic"),
        "llm": sum(1 for r in out if r["method"] == "llm"),
        "no_column": sum(1 for r in out if r["column"] is None),
    }
    summary["accuracy"] = round(summary["correct"] / summary["n"], 4) if summary["n"] else None
    (OUT / "e17_sum_scale_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()