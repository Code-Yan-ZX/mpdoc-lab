"""T006 pilot: evidence-sufficiency tracking with a page ledger (user-directed idea 2).

Baseline arm = T002 R2 results (single retrieval + single QA call over <=9 pages).
Treatment arm = adaptive loop with the SAME final page budget (9) and QA protocol:
  round 1: QA over the top-5 cached candidates (+ R2's own document_summary, so round-1 QA
           context matches baseline); then a text-only LEDGER call classifies the question
           type and decides sufficient vs which unchecked candidates (from the remaining
           top-30) to inspect next;
  rounds 2..3: add up to 4 pages per round (total cap 9), QA again, ledger again.
  Stop when the ledger says sufficient, the budget is exhausted, or max rounds reached.
  If at the end the ledger says insufficient + the QA said not-answerable -> final answer
  "Not answerable" (type unanswerable_check distinguishes confirmed-absent from not-yet).

Subsets: all GT-Not-answerable questions + answerable questions with >=2 evidence pages.
Judge: DeepSeek API (deepseek-flash) via evaluation/evaluate_responses.py, as everywhere.

Output: research/results/T006/sufficiency_results.jsonl (resumable) + per-sample traces.
"""
import argparse
import hashlib
import json
import os
import re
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
    p.add_argument("--samples_file", default="data/MMLongBench/samples.json")
    p.add_argument("--top_pages_cache", default="data/MMLongBench/query_top_pages/top_pages_k30_full.json")
    p.add_argument("--r2_results", default="research/results/T002/full_R2_results.json",
                   help="for document_summary reuse (round-1 QA context matches baseline)")
    p.add_argument("--baseline_summaries_dir", default="/home/yzx/doct/artifacts/mmlb/qwen35_9b/summaries")
    p.add_argument("--ledger_prompt_file", default=os.path.join(os.path.dirname(__file__), "sufficiency_ledger_prompt.txt"))
    p.add_argument("--qa_prompt_file", default="prompts/doc_qa_prompt.txt")
    p.add_argument("--data_base_path", default="data/MMLongBench/documents")
    p.add_argument("--output_file", default="research/results/T006/sufficiency_results.jsonl")
    p.add_argument("--log_file", default="research/results/T006/logs/pilot.log")
    p.add_argument("--base_url", default="http://127.0.0.1:8020/v1")
    p.add_argument("--model", default="docmemo-model")
    p.add_argument("--api_key", default="EMPTY")
    p.add_argument("--max_tokens_qa", type=int, default=2048)
    p.add_argument("--max_tokens_ledger", type=int, default=1500)
    p.add_argument("--image_dpi", type=int, default=150)
    p.add_argument("--initial_pages", type=int, default=5)
    p.add_argument("--pages_per_round", type=int, default=4)
    p.add_argument("--page_budget", type=int, default=9)
    p.add_argument("--max_rounds", type=int, default=3)
    p.add_argument("--cand_summary_chars", type=int, default=500)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--subsets", default="na,multi", help="na and/or multi")
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args()


class _ClientWrapper:
    def __init__(self, client, model):
        self._client = client
        self._model = model

    def create(self, **kwargs):
        kwargs.pop("model", None)
        return self._client.chat.completions.create(model=self._model, **kwargs)


def qkey(doc_id, question):
    return hashlib.sha1(f"{doc_id}\n{question}".encode("utf-8")).hexdigest()


def strip_think(text):
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S)


def parse_json_obj(text):
    text = strip_think(text)
    s, e = text.find("{"), text.rfind("}")
    if s < 0 or e <= s:
        return None
    try:
        return json.loads(text[s:e + 1])
    except Exception:
        return None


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

    samples = json.load(open(args.samples_file))
    cache = json.load(open(args.top_pages_cache))["entries"]
    r2 = {(r["input"]["doc_id"], r["input"]["question"]): r for r in json.load(open(args.r2_results))}
    baseline_pages = {}
    for fn in os.listdir(args.baseline_summaries_dir):
        if fn.endswith(".json"):
            baseline_pages[fn[:-5]] = json.load(open(os.path.join(args.baseline_summaries_dir, fn))).get("pages", {})
    ledger_template = open(args.ledger_prompt_file).read()

    subsets = set(args.subsets.split(","))
    sel = []
    for s in samples:
        is_na = s.get("answer") == "Not answerable"
        is_multi = (not is_na) and len(s.get("evidence_pages", [])) >= 2
        if ("na" in subsets and is_na) or ("multi" in subsets and is_multi):
            sel.append(s)
    done = set()
    if os.path.exists(args.output_file):
        with open(args.output_file) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done.add((r["doc_id"], r["question"]))
                except Exception:
                    continue
    if args.limit:
        sel = sel[: args.limit]
    P(f"[start] subset={sorted(subsets)} selected={len(sel)} done={len(done)}")

    client = OpenAI(api_key=args.api_key, base_url=args.base_url, timeout=1200)
    wrapper = _ClientWrapper(client, args.model)
    qargs = SimpleNamespace(text_only=False)
    lock = threading.Lock()
    counter = {"n": 0, "err": 0}
    t0 = time.time()

    def ledger_call(question, inspected, qa_response, remaining, budget_left, round_no):
        insp = "\n".join(f"- page {p}" for p in inspected) or "- (none)"
        rem = []
        for pg, summ in remaining:
            rem.append(f"=== Page {pg} ===\n{summ[: args.cand_summary_chars]}")
        prompt = (ledger_template
                  .replace("{question}", question)
                  .replace("{inspected_pages}", insp)
                  .replace("{qa_response}", qa_response or "(no response)")
                  .replace("{remaining_candidates}", "\n\n".join(rem) or "(none left)")
                  .replace("{budget_left}", str(budget_left))
                  .replace("{round_no}", str(round_no))
                  .replace("{max_rounds}", str(args.max_rounds)))
        try:
            resp = client.chat.completions.create(
                model=args.model, messages=[{"role": "user", "content": prompt}],
                max_tokens=args.max_tokens_ledger, temperature=0.1, top_p=0.001,
                extra_body={"repetition_penalty": 1.05,
                            "chat_template_kwargs": {"enable_thinking": False}})
            obj = parse_json_obj(resp.choices[0].message.content or "")
            return obj or {}, resp.choices[0].message.content or ""
        except Exception as e:
            return {}, f"ledger_error: {str(e)[:150]}"

    def work(s):
        doc_id, question = s["doc_id"], s["question"]
        if (doc_id, question) in done:
            return None
        key = qkey(doc_id, question)
        entry = cache.get(key)
        r2rec = r2.get((doc_id, question))
        if not entry or not r2rec:
            return {"doc_id": doc_id, "question": question, "skip": "no_cache_or_r2"}
        cand_order = []
        for p in entry.get("top_pages", [])[:30]:
            try:
                pi = int(p)
            except Exception:
                continue
            if pi > 0:
                cand_order.append(pi)
        pages_summ = baseline_pages.get(doc_id, {})
        doc_summary = r2rec.get("document_summary", "")

        inspected, added, rounds, ledger_history = [], [], [], []
        final_answer, final_type = "", "no_response"
        used_pages = []
        for round_no in range(1, args.max_rounds + 1):
            target = inspected or cand_order[: args.initial_pages]
            # grow page set for this round
            if round_no > 1 and added:
                for pg in added:
                    if pg not in inspected and len(inspected) < args.page_budget:
                        inspected.append(pg)
            pages_now = inspected if round_no > 1 else target
            if round_no == 1:
                pages_now = cand_order[: args.initial_pages]
                inspected = list(pages_now)
            used_pages = list(pages_now)

            pdf_path = os.path.join(args.data_base_path, doc_id)
            images, _ = convert_pdf_pages_to_base64_images(
                pdf_path, pages_now, args.image_dpi, extract_text=False)
            page_texts = ["" for _ in pages_now]
            try:
                resp = query_llm_with_images(
                    question, images, args.model, wrapper, args.max_tokens_qa,
                    args.qa_prompt_file, pages_now, page_texts, doc_summary,
                    args=qargs, client_img=wrapper)
            except Exception as e:
                rounds.append({"round": round_no, "pages": pages_now, "error": str(e)[:150]})
                break
            qa_text = resp if resp else ""
            answer, rtype = ("", "no_response") if not qa_text else postprocess_answer(qa_text)
            final_answer, final_type = answer, rtype

            remaining = [(pg, (pages_summ.get(str(pg), {}) or {}).get("summary", "")
                          if isinstance(pages_summ.get(str(pg), {}), dict) else "")
                         for pg in cand_order if pg not in pages_now]
            budget_left = args.page_budget - len(pages_now)
            obj, raw = ledger_call(question, pages_now, qa_text, remaining,
                                   budget_left, round_no)
            rounds.append({"round": round_no, "pages": pages_now,
                           "response_type": rtype, "answer": answer,
                           "ledger": obj, "ledger_raw_head": raw[:200]})
            ledger_history.append(obj)
            if obj.get("sufficiency") == "sufficient":
                break
            nxt = []
            for pg in (obj.get("next_pages") or []):
                try:
                    pg = int(pg)
                except Exception:
                    continue
                if pg in cand_order and pg not in pages_now and len(pages_now) + len(nxt) < args.page_budget + 1:
                    nxt.append(pg)
                if len(nxt) >= args.pages_per_round:
                    break
            if not nxt or round_no == args.max_rounds or budget_left <= 0:
                break
            added = nxt

        # final adjudication for unanswerable_check at budget exhaustion
        last_ledger = ledger_history[-1] if ledger_history else {}
        consolidation = None
        if final_type == "original":
            # QA response was unparseable (thinking truncated): consolidate a clean final
            # answer from the ledger's confirmed evidence (text-only call).
            facts = "\n".join(f"- page {e.get('page')}: {e.get('fact', '')}"
                              for e in (last_ledger.get("confirmed_evidence") or []))
            cons_prompt = (
                f"Question: {question}\n\nConfirmed evidence collected so far from the document:\n"
                f"{facts or '(none)'}\n\n"
                "Based ONLY on the confirmed evidence above, give the final answer to the question. "
                "If the evidence does not determine an answer, reply exactly: Not answerable.\n"
                "Respond with the final answer inside <answer>...</answer> tags and nothing else."
            )
            try:
                cresp = client.chat.completions.create(
                    model=args.model, messages=[{"role": "user", "content": cons_prompt}],
                    max_tokens=300, temperature=0.1, top_p=0.001,
                    extra_body={"repetition_penalty": 1.05,
                                "chat_template_kwargs": {"enable_thinking": False}})
                ctext = cresp.choices[0].message.content or ""
                cans, ctype = postprocess_answer(ctext)
                if ctype == "answer" and cans:
                    final_answer, final_type = cans, "answer_consolidated"
                    consolidation = {"consolidated_answer": cans}
                else:
                    consolidation = {"raw": ctext[:200]}
            except Exception as e:
                consolidation = {"error": str(e)[:150]}
        if (last_ledger.get("sufficiency") == "insufficient"
                and last_ledger.get("question_type") == "unanswerable_check"
                and final_type in ("not_answerable", "no_response", "")):
            final_answer, final_type = "Not answerable", "not_answerable_confirmed"

        return {"doc_id": doc_id, "question": question, "key": key,
                "gt_answer": s.get("answer"), "gt_evidence_pages": s.get("evidence_pages"),
                "final_answer": final_answer, "response_type": final_type,
                "pages_used": used_pages, "n_pages": len(used_pages),
                "n_qa_calls": len([r for r in rounds if "pages" in r]),
                "consolidation": consolidation,
                "rounds": rounds}

    jobs = [s for s in sel if (s["doc_id"], s["question"]) not in done]
    P(f"[jobs] {len(jobs)} samples")
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, s) for s in jobs]
        for fut in as_completed(futs):
            try:
                out = fut.result()
            except Exception as e:
                counter["err"] += 1
                P(f"[workerr] {str(e)[:200]}")
                traceback.print_exc()
                continue
            if out is None:
                continue
            with lock:
                with open(args.output_file, "a") as f:
                    f.write(json.dumps(out, ensure_ascii=False) + "\n")
                counter["n"] += 1
                if counter["n"] % 20 == 0:
                    el = time.time() - t0
                    P(f"[progress] {counter['n']}/{len(jobs)} err={counter['err']} "
                      f"elapsed={el / 60:.1f}m rate={counter['n'] / el * 60:.1f}/min")
    P(f"[done] n={counter['n']} err={counter['err']} elapsed={(time.time() - t0) / 60:.1f}m")


if __name__ == "__main__":
    main()
