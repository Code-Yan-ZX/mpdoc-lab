"""T005 step 1 (v2): generate contrastive "difference leads" and compose budget-matched summaries.

Design (v2, after free-rewrite proved uncontrollable in smoke tests — see report):
  1. Per (doc_id, question): one text-only call produces a <=3-sentence "difference lead"
     per candidate page (how this page differs from the other candidates).
  2. NUMBER GUARD: any number in a lead that does not literally occur in that question's
     candidate-summary corpus causes the offending sentence to be dropped (logged).
  3. COMPOSE: final summary = lead + "\\n\\n" + original summary, hard-capped at the
     original summary's character budget (round up to 50). When over budget, the original
     body is trimmed from the tail of its untagged prose FIRST, protecting
     <table_summary>/<figure_summary>/<image_summary> blocks.

So arm B = same information as arm A + difference-first lead, within the same per-page
character budget. No page images are read (text-only rewrite) — this isolates the
"keep candidate differences" organization mechanism from new-information acquisition.

Output: research/results/T005/contrastive_summaries.jsonl (one line per question, resumable):
  {"key","doc_id","question","ok","pages":{"N": composed},"leads":{"N": lead},
   "caps":{"N": int},"dropped_sentences":[...],"compose_truncated":[pages],"err"}
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from openai import OpenAI

NUM_RE = re.compile(r"\d+(?:[.,]\d+)*%?")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--samples_file", default="data/MMLongBench/samples.json")
    p.add_argument("--top_pages_cache", default="data/MMLongBench/query_top_pages/top_pages_k30_full.json")
    p.add_argument("--baseline_summaries_dir", default="/home/yzx/doct/artifacts/mmlb/qwen35_9b/summaries")
    p.add_argument("--prompt_file", default=os.path.join(os.path.dirname(__file__), "contrastive_lead_prompt.txt"))
    p.add_argument("--output_file", default="research/results/T005/contrastive_summaries.jsonl")
    p.add_argument("--log_file", default="research/results/T005/logs/gen_contrastive.log")
    p.add_argument("--base_url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", default="docmemo-model")
    p.add_argument("--max_tokens", type=int, default=6000)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--limit", type=int, default=0, help="only first N questions (smoke); 0 = all")
    p.add_argument("--max_retries", type=int, default=1)
    return p.parse_args()


def qkey(doc_id, question):
    return hashlib.sha1(f"{doc_id}\n{question}".encode("utf-8")).hexdigest()


def strip_think(text):
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S)


def parse_pages_json(text):
    text = strip_think(text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(text[start:end + 1])
    except Exception:
        return None
    pages = obj.get("pages") if isinstance(obj, dict) else None
    if not isinstance(pages, dict):
        return None
    out = {}
    for k, v in pages.items():
        try:
            out[str(int(k))] = str(v)
        except Exception:
            continue
    return out or None


def number_guard(lead, corpus_text):
    """Drop sentences containing numbers that never occur in the candidate-summary corpus."""
    kept, dropped = [], []
    for sent in SENT_SPLIT_RE.split(lead):
        nums = set(NUM_RE.findall(sent))
        if nums and not all(n in corpus_text for n in nums):
            dropped.append(sent.strip())
        else:
            kept.append(sent.strip())
    return " ".join(k for k in kept if k), dropped


def trim_body(body, allowed):
    """Trim original summary to `allowed` chars, protecting tagged visual-element blocks."""
    if len(body) <= allowed:
        return body
    tag_open = re.compile(r"<(table|figure|image)_summary>")
    m = tag_open.search(body)
    prose_end = m.start() if m else len(body)
    prose, rest = body[:prose_end], body[prose_end:]
    # first try: shorten prose at a sentence boundary, keep all tag blocks
    if rest and len(rest) <= allowed:
        budget = allowed - len(rest)
        if budget > 0:
            cut = prose[:budget]
            for sep in ["。", ". ", "."]:
                idx = cut.rfind(sep)
                if idx > budget * 0.5:
                    return cut[:idx + len(sep)] + "\n" + rest
        return rest
    # fall back: keep prose head + as many trailing tag blocks as fit
    head = body[: max(allowed, 0)]
    cut = head
    for sep in ["。", ". ", "."]:
        idx = cut.rfind(sep)
        if idx > allowed * 0.5:
            return cut[:idx + len(sep)]
    return cut


def compose(original, lead, cap):
    lead = (lead or "").strip()
    if not lead:
        return original.strip()[:cap], False
    allowed = cap - len(lead) - 2
    if allowed < 150:
        out = (lead + "\n\n" + original)
        return out[:cap], len(out) > cap
    body = original.strip()
    truncated = False
    if len(body) > allowed:
        body = trim_body(body, allowed)
        truncated = True
    return lead + "\n\n" + body, truncated


def build_prompt(template, question, cand_pages):
    blocks = []
    for page, summ in cand_pages:
        blocks.append(f"=== Page {page} ===\n{summ}")
    prompt = template.replace("{ncand}", str(len(cand_pages)))
    prompt = prompt.replace("{question}", question)
    prompt = prompt.replace("{page_summaries}", "\n\n".join(blocks))
    return prompt


def gen_leads(client, args, template, question, cand_pages):
    """Returns (leads dict, retries, err)."""
    prompt = build_prompt(template, question, cand_pages)
    err = ""
    for attempt in range(args.max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=args.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=0.001,
                extra_body={"repetition_penalty": 1.05,
                            "chat_template_kwargs": {"enable_thinking": False}},
            )
            text = resp.choices[0].message.content or ""
        except Exception as e:
            err = f"api:{str(e)[:120]}"
            time.sleep(3)
            continue
        pages = parse_pages_json(text)
        if pages is None:
            err = "parse"
            continue
        missing = [str(p) for p, _ in cand_pages if str(p) not in pages]
        if missing and attempt < args.max_retries:
            prompt = (prompt + f"\n\nFIX: your JSON missed pages {', '.join(missing)}. "
                      "Output the complete corrected JSON object again, nothing else.")
            continue
        for p, _ in cand_pages:
            pages.setdefault(str(p), "")
        return pages, attempt, ""
    return None, args.max_retries, err or "exhausted"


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

    with open(args.prompt_file) as f:
        template = f.read()
    with open(args.samples_file) as f:
        samples = json.load(f)
    cache = json.load(open(args.top_pages_cache))["entries"]

    baseline = {}
    for fn in os.listdir(args.baseline_summaries_dir):
        if fn.endswith(".json"):
            baseline[fn[:-5]] = json.load(open(os.path.join(args.baseline_summaries_dir, fn))).get("pages", {})

    done = set()
    if os.path.exists(args.output_file):
        with open(args.output_file) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["key"])
                except Exception:
                    continue
    P(f"[start] v2 lead-mode samples={len(samples)} cache_entries={len(cache)} already_done={len(done)}")

    client = OpenAI(api_key="EMPTY", base_url=args.base_url, timeout=1800)

    jobs = []
    for s in samples:
        doc_id, question = s["doc_id"], s["question"]
        key = qkey(doc_id, question)
        if key in done:
            continue
        entry = cache.get(key)
        if not entry:
            P(f"[skip-no-cache] {doc_id} | {question[:60]}")
            continue
        pages = baseline.get(doc_id, {})
        cand = []
        for p in entry.get("top_pages", [])[:30]:
            try:
                pi = int(p)
            except Exception:
                continue
            summ = pages.get(str(pi)) or pages.get(pi)
            summ = summ.get("summary", "") if isinstance(summ, dict) else (summ or "")
            if summ.strip():
                cand.append((pi, summ))
        if len(cand) < 2:
            P(f"[skip-few-cands:{len(cand)}] {doc_id} | {question[:60]}")
            continue
        jobs.append((key, doc_id, question, cand))
    if args.limit:
        jobs = jobs[: args.limit]
    P(f"[jobs] {len(jobs)} to process")

    t0 = time.time()
    n_ok = n_fail = 0
    stats = {"dropped_sents": 0, "truncated_pages": 0, "total_pages": 0}

    def work(job):
        key, doc_id, question, cand = job
        corpus = "\n".join(summ for _, summ in cand)
        leads, retries, err = gen_leads(client, args, template, question, cand)
        if leads is None:
            return {"key": key, "doc_id": doc_id, "question": question, "ok": False,
                    "pages": {}, "leads": {}, "caps": {}, "dropped_sentences": [],
                    "compose_truncated": [], "retries": retries, "err": err}
        caps, composed, dropped_all, trunc = {}, {}, [], []
        for page, summ in cand:
            k = str(page)
            cap = max(300, (len(summ) + 49) // 50 * 50)
            caps[k] = cap
            lead, dropped = number_guard(leads.get(k, ""), corpus)
            dropped_all += dropped
            out, tr = compose(summ, lead, cap)
            composed[k] = out
            if tr:
                trunc.append(k)
            stats["dropped_sents"] += len(dropped)
            stats["truncated_pages"] += int(tr)
            stats["total_pages"] += 1
        return {"key": key, "doc_id": doc_id, "question": question, "ok": True,
                "pages": composed, "leads": leads, "caps": caps,
                "dropped_sentences": dropped_all, "compose_truncated": trunc,
                "retries": retries, "err": ""}

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(work, j): j for j in jobs}
        for fut in as_completed(futs):
            rec = fut.result()
            with open(args.output_file, "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if rec["ok"]:
                n_ok += 1
            else:
                n_fail += 1
                P(f"[fail] {rec['doc_id']} | {rec['question'][:60]} | {rec['err']}")
            if (n_ok + n_fail) % 50 == 0:
                el = time.time() - t0
                P(f"[progress] {n_ok + n_fail}/{len(jobs)} ok={n_ok} fail={n_fail} "
                  f"elapsed={el / 60:.1f}m dropped_sents={stats['dropped_sents']} "
                  f"truncated={stats['truncated_pages']}/{stats['total_pages']}")

    P(f"[done] ok={n_ok} fail={n_fail} elapsed={(time.time() - t0) / 60:.1f}m stats={stats}")


if __name__ == "__main__":
    main()
