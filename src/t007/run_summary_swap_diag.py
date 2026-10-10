"""T007 diagnostic: are QA answers driven by the retrieval-stage document summary?

Fixes the ORIGINAL QA inputs (doc_id, question, selected pages from T002 R2 results — the
same first-9-page cap ReasoningAgent applied) and only changes the <document_summary> field
of the QA prompt:

  control : the R2 run's own document_summary (fresh call, same settings) — measures noise
  swap    : the document_summary of a DIFFERENT document (deterministic derangement)
  none    : empty document_summary

Page texts are empty ([""] * n) to match the R2 condition exactly: the legacy reasoning agent
expects data/MMLongBench/text_doc/ which does not exist on this server, so R2 ran with empty
PAGE_TEXT everywhere (verified by code path + missing dir).

Output: research/results/T007/swap_diag_results.jsonl (resumable, one line per sample with
all three conditions).
"""
import argparse
import json
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from openai import OpenAI
from modules.step03_target_page_qa import (
    convert_pdf_pages_to_base64_images,
    query_llm_with_images,
    postprocess_answer,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--r2_results", default="research/results/T002/full_R2_results.json")
    p.add_argument("--data_base_path", default="data/MMLongBench/documents")
    p.add_argument("--qa_prompt_file", default="prompts/doc_qa_prompt.txt")
    p.add_argument("--output_file", default="research/results/T007/swap_diag_results.jsonl")
    p.add_argument("--log_file", default="research/results/T007/logs/diag.log")
    p.add_argument("--base_url", default="http://127.0.0.1:8010/v1")
    p.add_argument("--model", default="docmemo-model")
    p.add_argument("--api_key", default="EMPTY")
    p.add_argument("--max_tokens_qa", type=int, default=2048)
    p.add_argument("--image_dpi", type=int, default=150)
    p.add_argument("--max_pages", type=int, default=9)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--limit", type=int, default=0, help="first N samples (smoke); 0 = all")
    return p.parse_args()


class _ClientWrapper:
    """Minimal .create() wrapper matching what step03 expects (no autogen cache)."""

    def __init__(self, client, model):
        self._client = client
        self._model = model

    def create(self, **kwargs):
        kwargs.pop("model", None)
        return self._client.chat.completions.create(model=self._model, **kwargs)


def rget(rec, key, default=None):
    """R2 result rows keep doc_id/question under rec['input']; other fields at top level."""
    if key in rec:
        return rec[key]
    return rec.get("input", {}).get(key, default)


def build_swap_map(records):
    """index i gets the document_summary of the next record with a different doc_id."""
    n = len(records)
    swap = {}
    for i in range(n):
        j = (i + 1) % n
        while rget(records[j], "doc_id") == rget(records[i], "doc_id"):
            j = (j + 1) % n
            if j == (i + 1) % n:
                break
        if rget(records[j], "doc_id") != rget(records[i], "doc_id"):
            swap[i] = rget(records[j], "document_summary", "")
    return swap


def done_keys(path):
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done.add((r["doc_id"], r["question"]))
                except Exception:
                    continue
    return done


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    os.makedirs(os.path.dirname(args.log_file), exist_ok=True)
    log = open(args.log_file, "a")

    def P(*a):
        msg = " ".join(str(x) for x in a)
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    records = json.load(open(args.r2_results))
    swap_map = build_swap_map(records)
    done = done_keys(args.output_file)
    P(f"[start] r2_records={len(records)} done={len(done)}")

    client = OpenAI(api_key=args.api_key, base_url=args.base_url, timeout=1200)
    wrapper = _ClientWrapper(client, args.model)
    qargs = SimpleNamespace(text_only=False)
    lock = threading.Lock()
    counter = {"n": 0, "err": 0}
    t0 = time.time()

    def work(idx_rec):
        idx, rec = idx_rec
        key = (rget(rec, "doc_id"), rget(rec, "question"))
        if key in done:
            return None
        doc_id, question = key
        pages = []
        for p in rec.get("relevant_pages", []):
            try:
                pi = int(p)
            except Exception:
                continue
            if pi > 0 and pi not in pages:
                pages.append(pi)
        pages = pages[: args.max_pages]
        if not pages:
            return {"doc_id": doc_id, "question": question, "skip": "no_pages"}
        pdf_path = os.path.join(args.data_base_path, doc_id)
        images, _ = convert_pdf_pages_to_base64_images(
            pdf_path, pages, args.image_dpi, extract_text=False
        )
        page_texts = ["" for _ in pages]

        conditions = {
            "control": rec.get("document_summary", ""),
            "swap": swap_map.get(idx, ""),
            "none": "",
        }
        out = {"doc_id": doc_id, "question": question, "pages": pages,
               "n_images": len(images), "conditions": {}}
        for cond, dsum in conditions.items():
            try:
                resp = query_llm_with_images(
                    question, images, args.model, wrapper, args.max_tokens_qa,
                    args.qa_prompt_file, pages, page_texts, dsum,
                    args=qargs, client_img=wrapper,
                )
                if resp:
                    answer, rtype = postprocess_answer(resp)
                else:
                    answer, rtype = "", "no_response"
                out["conditions"][cond] = {"final_answer": answer, "response_type": rtype}
            except Exception as e:
                out["conditions"][cond] = {"final_answer": "", "response_type": "error",
                                           "error": str(e)[:200]}
                with lock:
                    counter["err"] += 1
                traceback.print_exc()
        return out

    jobs = [(i, r) for i, r in enumerate(records) if (rget(r, "doc_id"), rget(r, "question")) not in done]
    if args.limit:
        jobs = jobs[: args.limit]
    P(f"[jobs] {len(jobs)} samples x 3 conditions")

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, j) for j in jobs]
        for fut in as_completed(futs):
            try:
                out = fut.result()
            except Exception as e:
                counter["err"] += 1
                P(f"[workerr] {str(e)[:200]}")
                continue
            if out is None:
                continue
            with lock:
                with open(args.output_file, "a") as f:
                    f.write(json.dumps(out, ensure_ascii=False) + "\n")
                counter["n"] += 1
                if counter["n"] % 25 == 0:
                    el = time.time() - t0
                    P(f"[progress] {counter['n']}/{len(jobs)} err={counter['err']} "
                      f"elapsed={el / 60:.1f}m rate={counter['n'] / el * 60:.1f}/min")

    P(f"[done] n={counter['n']} err={counter['err']} elapsed={(time.time() - t0) / 60:.1f}m")


if __name__ == "__main__":
    main()
