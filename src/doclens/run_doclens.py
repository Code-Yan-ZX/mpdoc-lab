"""T009 - DocLens reproduction (arXiv 2511.11552), main pipeline.

Faithful reimplementation from the paper (no official code exists):
  Lens Module:
    - Page Navigator: OCR text for every page (MinerU, paper's parsing tool) +
      all page screenshots interleaved with that text; sample T_e=8 at tau=0.7;
      union of located_pages -> E_pred. Chunking (paper App. C.1) when the
      estimated context exceeds the window: pages are split into chunks processed
      in parallel, E_pred sets merged (chunk size K<=50, Claude setting in paper).
    - Element Localizer: layout-detection bounding boxes (MinerU) on E_pred pages;
      visual elements cropped from the page screenshot (Eq. 8).
  Reasoning Module:
    - Answer Sampler: T_a=8 samples at tau=0.7 over evidence
      S = {(page screenshot, OCR markdown text, zoomed-in crops)}.
    - Adjudicator: text-only, cross-examines the T_a analyses and picks the final
      answer. Temperature 0 (paper does not specify; determinism preferred).

Config consistent with our SimpleDoc+ runs (user directive): backbone Qwen3.5-9B
(vLLM OpenAI server, served as docmemo-model), 1091-question samples.json,
dpi=144 page PNGs, judge = gpt-6-luna via evaluation/evaluate_responses.py.

Sharded + resumable: --stage nav|answer|adjudicate, --shard/--n_shards by doc;
each stage appends per-question rows to a shard jsonl and skips existing keys.

Deviations from the paper (documented, content-level prompts unchanged):
  - question placed AFTER the pages in the Page-Navigator user message (exact
    prefix-cache reuse of the per-document page block across the T_e samples and
    across questions of the same document; the paper's Eq. 6 does not fix order);
  - images downscaled to a per-page pixel budget (Qwen3.5-9B 131K window vs the
    paper's 1M-token Gemini window) with the paper's halve-resolution fallback
    (App. C.1 Miscellaneous) applied to the Answer-Sampler evidence.
"""
import os
import re
import sys
import json
import argparse
import traceback
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

from openai import OpenAI

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompts import PAGE_NAVIGATOR_SYSTEM, ANSWER_SAMPLER_SYSTEM, ADJUDICATOR_SYSTEM
from imaging import (page_png, image_part, crop_part, est_text_tokens,
                     NAV_BUDGET, ANSWER_BUDGET, NAV_PAGE_PIXEL_BUDGET, PARSE_DIR, OUT_DIR)

REPO = "/home/yzx/doct/mpdoc-lab"
SAMPLES = f"{REPO}/data/MMLongBench/samples.json"


def load_parse(doc_id):
    with open(f"{PARSE_DIR}/{doc_stem_safe(doc_id)}.json", encoding="utf-8") as f:
        return json.load(f)


def doc_stem_safe(doc_id):
    return doc_id[:-4] if doc_id.endswith(".pdf") else doc_id


def load_jsonl(path):
    rows = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    return rows


def append_row(path, row, lock):
    with lock:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------- robust JSON extraction ----------------

def extract_json_obj(text):
    """First balanced {...} in the text -> dict, else None."""
    if not text:
        return None
    text = text.strip()
    m = re.search(r"\{", text)
    if not m:
        return None
    start = m.start()
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    return None
    return None


def parse_nav_pages(text, n_pages):
    """located_pages from one navigator sample -> sorted list of 1-based page ints."""
    pages = set()
    obj = extract_json_obj(text)
    raw = None
    if obj is not None:
        raw = obj.get("located_pages", raw)
    if raw is None:
        m = re.search(r"located_pages\"\s*:\s*(\[[^\]]*\])", text or "")
        if m:
            raw = m.group(1)
    if raw is None:
        return []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            raw = [int(x) for x in re.findall(r"\d+", raw)]
    if isinstance(raw, (int, float)):
        raw = [raw]
    for x in raw or []:
        try:
            p = int(x)
            if 1 <= p <= n_pages:
                pages.add(p)
        except (TypeError, ValueError):
            continue
    return sorted(pages)


def parse_prediction(text):
    obj = extract_json_obj(text)
    if obj is not None and isinstance(obj.get("prediction"), str):
        return obj["prediction"].strip(), obj.get("analysis", "")
    # fallback: regex the prediction field straight out of malformed/truncated JSON
    m = re.search(r"\"prediction\"\s*:\s*\"((?:[^\"\\]|\\.)*)\"", text or "", re.S)
    if m:
        try:
            return json.loads(f'"{m.group(1)}"').strip(), ""
        except json.JSONDecodeError:
            return m.group(1).strip(), ""
    return (text or "").strip(), ""


# ---------------- Page Navigator ----------------

def build_nav_chunks(parse):
    """Greedy page chunks under NAV_BUDGET (paper C.1 chunking; K<=50 hard cap)."""
    n = parse["n_pages"]
    pages = sorted(int(k) for k in parse["pages"].keys())
    chunks, cur, cur_cost = [], [], 0
    for p in pages:
        info = parse["pages"][str(p)]
        cost = (est_text_tokens(info.get("text", "")) + 800)  # 800 = image tokens at NAV_PAGE_PIXEL_BUDGET
        if cur and (cur_cost + cost > NAV_BUDGET or len(cur) >= 50):
            chunks.append(cur)
            cur, cur_cost = [], 0
        cur.append(p)
        cur_cost += cost
    if cur:
        chunks.append(cur)
    return n, chunks


def nav_user_content(parse, chunk, question):
    content = [{
        "type": "text",
        "text": "Below are the pages of the document in order. Each page is followed "
                "by its OCR-extracted text (Markdown). Identify every page that might "
                "contain information useful for answering the question given at the end.\n"
        }]
    for p in chunk:
        info = parse["pages"].get(str(p), {})
        content.append({"type": "text", "text": f"--- Page {p} ---"})
        content.append(image_part(page_png(parse["doc_id"], p), NAV_PAGE_PIXEL_BUDGET))
        content.append({"type": "text", "text": (info.get("text") or "").strip() or "(no OCR text)"})
    content.append({"type": "text", "text": f"Question: {question}"})
    return content


def run_nav(args, client, samples, done):
    out = f"{OUT_DIR}/nav/shard{args.shard}.jsonl"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    lock = Lock()
    parse_cache = {}

    def work(row):
        key = (row["doc_id"], row["question"])
        if key in done:
            return
        try:
            parse = parse_cache.setdefault(row["doc_id"], load_parse(row["doc_id"]))
            n_pages, chunks = build_nav_chunks(parse)
            union = set()
            all_preds = []
            for chunk in chunks:  # paper: chunks processed in parallel; sequential here is
                content = nav_user_content(parse, chunk, row["question"])  # cache-equivalent
                resp = client.chat.completions.create(
                    model=args.served_model,
                    messages=[{"role": "system", "content": PAGE_NAVIGATOR_SYSTEM},
                              {"role": "user", "content": content}],
                    temperature=0.7, max_tokens=1024, n=args.n_samples, timeout=1800,
                )
                for ch in resp.choices:
                    pages = parse_nav_pages(ch.message.content, n_pages)
                    union.update(pages)
                    all_preds.append(parse_prediction(ch.message.content)[0])
            append_row(out, {"doc_id": row["doc_id"], "question": row["question"],
                             "evidence_pages": sorted(union), "n_pages": n_pages,
                             "n_chunks": len(chunks),
                             "per_sample_preds": all_preds}, lock)
        except Exception:
            append_row(out, {"doc_id": row["doc_id"], "question": row["question"],
                             "error": traceback.format_exc()[-2000:]}, lock)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(work, samples))
    print(f"[nav] shard {args.shard} done", flush=True)


# ---------------- Answer Sampler ----------------

def build_evidence(parse, pages, px_page):
    """Evidence S for the sampled pages: (page screenshot, OCR text, zoomed-in
    crops of detected visual elements) per page. Returns (content, est_tokens)."""
    content = []
    est = 0
    for p in pages:
        info = parse["pages"].get(str(p), {})
        content.append({"type": "text", "text": f"--- Page {p} ---"})
        content.append(image_part(page_png(parse["doc_id"], p), px_page))
        est += px_page // 1024
        content.append({"type": "text", "text": "Text extracted from this page (Markdown):"})
        txt = (info.get("text") or "").strip() or "(no OCR text)"
        content.append({"type": "text", "text": txt})
        est += est_text_tokens(txt)
        blocks = [b for b in info.get("blocks", []) if b.get("bbox_norm")]
        if blocks:
            content.append({"type": "text",
                            "text": "--- Zoomed-in Figures and Charts of this page ---"})
            for b in blocks:
                part = crop_part(page_png(parse["doc_id"], p), b["bbox_norm"],
                                 max_pixels=NAV_PAGE_PIXEL_BUDGET)
                if part:
                    content.append(part)
                    est += (b.get("est_pixels") or NAV_PAGE_PIXEL_BUDGET) // 1024
    return content, est


def run_answer(args, client, samples, done):
    out = f"{OUT_DIR}/answer/shard{args.shard}.jsonl"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    lock = Lock()
    nav_rows = {}
    for r in load_jsonl(f"{OUT_DIR}/nav/shard{args.shard}.jsonl"):
        if "evidence_pages" in r:
            nav_rows[(r["doc_id"], r["question"])] = r
    parse_cache = {}

    def work(row):
        key = (row["doc_id"], row["question"])
        if key in done:
            return
        nav = nav_rows.get(key)
        if nav is None or "evidence_pages" not in nav:
            append_row(out, {"doc_id": row["doc_id"], "question": row["question"],
                             "error": "missing nav row"}, lock)
            return
        try:
            parse = parse_cache.setdefault(row["doc_id"], load_parse(row["doc_id"]))
            pages = nav["evidence_pages"] or [1]  # empty E_pred -> fall back to page 1
            px = None
            for _ in range(4):  # paper Misc.: halve resolution on oversize, retry
                px = px or 1_900_000  # dpi=144 full resolution
                content, est = build_evidence(parse, pages, px)
                if est <= ANSWER_BUDGET:
                    break
                px //= 2
            content = ([{"type": "text", "text": f"Question: {row['question']}\n"}]
                       + content)
            resp = client.chat.completions.create(
                model=args.served_model,
                messages=[{"role": "system", "content": ANSWER_SAMPLER_SYSTEM},
                          {"role": "user", "content": content}],
                temperature=0.7, max_tokens=1536, n=args.n_samples, timeout=1800,
            )
            samples_out = []
            for ch in resp.choices:
                pred, analysis = parse_prediction(ch.message.content)
                samples_out.append({"analysis": analysis, "prediction": pred,
                                    "raw": ch.message.content})
            append_row(out, {"doc_id": row["doc_id"], "question": row["question"],
                             "evidence_pages": pages, "px_page": px,
                             "samples": samples_out}, lock)
        except Exception:
            append_row(out, {"doc_id": row["doc_id"], "question": row["question"],
                             "error": traceback.format_exc()[-2000:]}, lock)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(work, samples))
    print(f"[answer] shard {args.shard} done", flush=True)


# ---------------- Adjudicator ----------------

def run_adjudicate(args, client, samples, done):
    out = f"{OUT_DIR}/final/shard{args.shard}.jsonl"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    lock = Lock()
    ans_rows = {}
    for r in load_jsonl(f"{OUT_DIR}/answer/shard{args.shard}.jsonl"):
        if "samples" in r:
            ans_rows[(r["doc_id"], r["question"])] = r

    def work(row):
        key = (row["doc_id"], row["question"])
        if key in done:
            return
        ans = ans_rows.get(key)
        if ans is None or "samples" not in ans:
            append_row(out, {"doc_id": row["doc_id"], "question": row["question"],
                             "error": "missing answer row"}, lock)
            return
        try:
            lines = [f"** Question:**\n\n{row['question']}\n",
                     "** List of Agent Analyses and Answers:**\n"]
            for i, s in enumerate(ans["samples"], 1):
                lines.append(f"Agent {i}\n\nAnalysis: {s['analysis']}\n\n"
                             f"Answer: {s['prediction']}\n")
            resp = client.chat.completions.create(
                model=args.served_model,
                messages=[{"role": "system", "content": ADJUDICATOR_SYSTEM},
                          {"role": "user", "content": "\n".join(lines)}],
                temperature=0.0, max_tokens=2048, timeout=600,
            )
            pred, analysis = parse_prediction(resp.choices[0].message.content)
            append_row(out, {"doc_id": row["doc_id"], "question": row["question"],
                             "predicted_answer": pred, "adjudicator_analysis": analysis,
                             "raw_response": resp.choices[0].message.content,
                             "arm": "doclens",
                             "pages_used": ans.get("evidence_pages", [])}, lock)
        except Exception:
            append_row(out, {"doc_id": row["doc_id"], "question": row["question"],
                             "error": traceback.format_exc()[-2000:]}, lock)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(work, samples))
    print(f"[adjudicate] shard {args.shard} done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["nav", "answer", "adjudicate"], required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--base_url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--served_model", default="docmemo-model")
    ap.add_argument("--n_samples", type=int, default=8, help="T_e (nav) / T_a (answer)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N questions")
    args = ap.parse_args()

    all_samples = json.load(open(SAMPLES, encoding="utf-8"))
    docs = sorted({r["doc_id"] for r in all_samples})
    shard_docs = set(docs[args.shard::args.n_shards])
    samples = [r for r in all_samples if r["doc_id"] in shard_docs]
    if args.limit:
        samples = samples[:args.limit]

    stage_files = {"nav": "nav", "answer": "answer", "adjudicate": "final"}
    out = f"{OUT_DIR}/{stage_files[args.stage]}/shard{args.shard}.jsonl"
    done = {(r["doc_id"], r["question"]) for r in load_jsonl(out) if "error" not in r}
    todo = [r for r in samples if (r["doc_id"], r["question"]) not in done]
    print(f"[{args.stage}] shard {args.shard}: {len(todo)}/{len(samples)} to do", flush=True)

    client = OpenAI(base_url=args.base_url, api_key="EMPTY")
    {"nav": run_nav, "answer": run_answer, "adjudicate": run_adjudicate}[args.stage](
        args, client, todo, done)


if __name__ == "__main__":
    main()
